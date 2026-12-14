# -*- coding: utf-8 -*-
"""SP-SMAL 统一动物模板（UAT）：同拓扑跨类群参数化网格生成器。

核心设计（研究方案 §3.1）：
  V = V_body(躯干截面链) + V_limbs(4×3 节肢体链) —— 顶点数与连边固定，
  类群由参数连续刻画：肢体长度 l→0 时肢体退化为贴身凸起（鱼形），
  l 大时伸展为站姿四肢（犬形）。鱼与四足是同一模板的参数特例，
  这正是 S1 拓扑先验的可测含义。

坐标系：x∈[0,1] 主轴（吻端/头端 → 尾/髋端），y 背腹（+背），z 左右（+左）。
单位：体长归一 BL。鳍（背鳍/臀鳍/尾鳍）以系数作用于躯干截面局部顶点，
不新增顶点（保持同拓扑）。

结构参数 β（12 维，S3 对称先验下肢体左右共享）：
  0 k_body    躯干最大半高（体高负担因子）
  1 k_head    头部收缩率（吻端钝锐 / 头包络大小）
  2 k_peduncle 尾柄系数
  3 k_finD    背鳍高度系数（鱼类群 >0，四足 =0）
  4 k_finA    臀鳍高度系数
  5 k_tail    尾鳍展长系数
  6 l_front   前肢总长（0 = 无前肢）
  7 l_hind    后肢总长
  8 g_limbs   肢体粗细（锥形基半径系数）
  9 h_neck    前躯抬升（颈向曲率，四足用）
 10 k_headsze 头部截面放大（四足用）
 11 k_girth   躯干左右半轴系数（侧扁↔滚圆）
"""
from __future__ import annotations

import numpy as np

# 模板布局（顶点数固定 → 同拓扑）
NX, NY, NZ = 33, 7, 7          # 躯干：33 截面 × 7 点截面环（y/z 共享环索引，
                               # 对角截面布局，要求 NY == NZ）
LIMB_SEGS, LIMB_RING, LIMB_DIV = 3, 5, 8   # 肢体：3 节 × 5 环 × 8 向
N_LIMBS = 4
V_BODY = NX * NY               # 实际躯干顶点数（=231；7×7 外积未实现，
                               # 截面为 7 点对角环，所有实验均在此口径下）
V_LIMB = N_LIMBS * LIMB_SEGS * LIMB_RING * LIMB_DIV
V_TOTAL = V_BODY + V_LIMB
BETA_DIM = 12

# 肢体挂点（肩 x=0.24，髋 x=0.70；左右对称）
LIMB_ANCHORS = np.array([
    [0.24, -1.0, +0.55],   # 左前肢（y 由挂点处躯干半高决定，符号占位）
    [0.24, -1.0, -0.55],   # 右前肢
    [0.70, -1.0, +0.55],   # 左后肢
    [0.70, -1.0, -0.55],   # 右后肢
])
# 肢体节段方向（单位向量 × 节长比例）：站立姿态 —— 上臂竖直向下，
# 前臂微前倾，掌部竖直（简化三节链，不作姿态自由度）
_SEG_FRAC = np.array([0.45, 0.35, 0.20])
_SEG_TILT = np.array([0.0, 0.15, 0.0])   # 前臂前倾角（弧度，绕 z）


def body_halfaxes(beta: np.ndarray, x: np.ndarray):
    """躯干截面半轴 (a 左右, b 背腹) —— 承接 FISH-SMAL core.py 的形态学包络，
    扩展 k_girth / k_headsze / h_neck 三个四足维度。"""
    k_body, k_head, k_ped, k_fd, k_fa, k_tail, *_ = np.clip(beta, -8, 8)[:6]
    k_headsze = np.clip(beta[10], 0.5, 2.0) if len(beta) > 10 else 1.0
    k_girth = np.clip(beta[11], 0.3, 3.0) if len(beta) > 11 else 1.0
    x = np.asarray(x, dtype=float)
    b_body = float(np.clip(k_body, 0.02, 0.6))
    b = b_body * (0.62 + 0.38 * np.exp(-((x - 0.38) / 0.30) ** 2))          # 主躯干包络
    head_m = x < 0.08
    b[head_m] *= np.exp(np.clip(np.log(0.75 + 0.25 * x[head_m] / 0.08),
                                -20, 20) * k_head)                          # 吻端收缩
    ped = x > 0.70
    b[ped] = b_body * k_ped * (1.0 + 0.35 * (x[ped] - 0.70) / 0.30)         # 尾柄段
    tail = x >= 0.92
    b[tail] = b_body * k_tail                                               # 尾鳍段
    a = k_girth * 0.42 * b * (0.85 + 0.15 * np.exp(-((x - 0.35) / 0.4) ** 2))
    # 四足头部放大（x<0.18 截面整体放大，头身比）
    hm = x < 0.18
    a[hm] *= k_headsze
    b[hm] *= k_headsze
    a = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)
    b = np.nan_to_num(b, nan=0.0, posinf=1.0, neginf=0.0)
    return a, b


def _neck_lift(beta, x):
    """前躯背腹抬升（四足颈部曲线）：y 偏移场，幅度 h_neck。"""
    h = float(np.clip(beta[9], 0.0, 0.5)) if len(beta) > 9 else 0.0
    return h * np.exp(-((x - 0.12) / 0.18) ** 2)


def make_body(beta: np.ndarray) -> np.ndarray:
    """躯干顶点（含鳍系数作用于局部截面）—— 向量化构造。"""
    xs = np.linspace(0.0, 1.0, NX)
    a_ax, b_ax = body_halfaxes(beta, xs)
    k_fd, k_fa = float(np.clip(beta[3], 0.0, 3.0)), float(np.clip(beta[4], 0.0, 3.0))
    ys = np.linspace(-1, 1, NY)
    zs = np.linspace(-1, 1, NZ)
    lift = _neck_lift(beta, xs)
    yy = np.sign(ys) * np.abs(ys) ** 0.85                       # (NY,) 一维
    zz = np.sign(zs) * np.abs(zs) ** 0.85                       # (NZ,) 一维
    sy = np.sqrt(np.maximum(1e-9, 1 - zz ** 2))                 # (NZ,)
    sz = np.sqrt(np.maximum(1e-9, 1 - yy ** 2))                 # (NY,)
    b3 = b_ax[:, None, None]                                    # (NX,1,1)
    a3 = a_ax[:, None, None]
    vy = b3 * yy * sy                                            # (NX,NY,NZ)
    mD = ((xs >= 0.35) & (xs <= 0.62))[:, None, None]
    mA = ((xs >= 0.55) & (xs <= 0.78))[:, None, None]
    vy = np.where((yy > 0) & mD, vy * k_fd, vy)                 # 背鳍膜
    vy = np.where((yy < 0) & mA, vy * k_fa, vy)                 # 臀鳍膜
    vy = vy + lift[:, None, None]                                # 颈部抬升（后置）
    vz = a3 * zz * sz
    vx = np.broadcast_to(xs[:, None, None], vy.shape)
    return np.stack([vx, vy, vz], axis=-1).reshape(-1, 3)


def make_limbs(beta: np.ndarray, body: np.ndarray) -> np.ndarray:
    """四肢顶点：4 条 3 节锥形链，从躯干挂点垂直向下。

    肢体长度 l→0 时各节长→0、半径受限，顶点收缩为贴身凸起（鱼形特例）。
    挂点 y 取挂点 x 处躯干实际底面（近似 b(x)）。
    beta 可选第 13 维 d_side：右肢长度 = l − d_side（E4 左右不对称消融）。
    """
    l_front = float(np.clip(beta[6], 0.0, 0.6))
    l_hind = float(np.clip(beta[7], 0.0, 0.6))
    g = float(np.clip(beta[8], 0.0, 3.0))
    d_side = float(np.clip(beta[12], -0.3, 0.3)) if len(beta) > 12 else 0.0
    verts = np.zeros((V_LIMB, 3))
    ring_t = np.linspace(0.0, 1.0, LIMB_RING)                  # 节内轴向参数
    ang = np.linspace(0, 2 * np.pi, LIMB_DIV, endpoint=False)
    xs_ax = np.linspace(0.0, 1.0, NX)
    for li in range(N_LIMBS):
        ax, _, az = LIMB_ANCHORS[li]
        L = l_front if li < 2 else l_hind
        if d_side != 0.0 and LIMB_ANCHORS[li][2] < 0:      # 右肢缩短 d_side
            L = float(np.clip(L - d_side, 0.0, 0.6))
        b_at = body_halfaxes(beta, np.array([ax]))[1][0]
        anchor = np.array([ax, -b_at * 0.85, az * body_halfaxes(beta, np.array([ax]))[0][0]])
        r_base = max(g * 0.035, 1e-4)                           # 肢体基半径
        # 节段方向：上臂竖直向下，前臂前倾，掌竖直
        dir0 = np.array([0.0, -1.0, 0.0])
        t1 = _SEG_TILT[1]
        dir1 = np.array([np.sin(t1), -np.cos(t1), 0.0])
        dir2 = np.array([0.0, -1.0, 0.0])
        dirs = [dir0, dir1, dir2]
        base = anchor.copy()
        for seg in range(LIMB_SEGS):
            seg_len = L * _SEG_FRAC[seg]
            for ri, t in enumerate(ring_t):
                c = base + dirs[seg] * (seg_len * t)
                r = r_base * (1.0 - 0.35 * (seg + t) / LIMB_SEGS)  # 近粗远细锥形
                for di, th in enumerate(ang):
                    # 截面圆位于垂直节段方向的平面（简化用 xz 平面圆）
                    idx = (li * LIMB_SEGS + seg) * LIMB_RING * LIMB_DIV \
                        + ri * LIMB_DIV + di
                    verts[idx] = [c[0] + r * np.cos(th) * 0.4, c[1],
                                  c[2] + r * np.sin(th)]
            base = base + dirs[seg] * seg_len
    return verts


def make_animal(beta: np.ndarray) -> np.ndarray:
    """结构参数 β → 同拓扑网格顶点 (V_TOTAL, 3)。"""
    beta = np.asarray(beta, dtype=float)
    body = make_body(beta)
    limbs = make_limbs(beta, body)
    return np.vstack([body, limbs]).astype(np.float64)


# ----------------------------------------------------------------------
# 观测特征提取（fit_beta 的输入）：截面包络 + 肢体伸展统计
# ----------------------------------------------------------------------
def observe(verts: np.ndarray, n_bins: int = 32):
    """从（可能带噪）顶点提取观测特征 —— 向量化。

    返回 dict：
      ry, rz  : (n_bins,) 截面半高/半宽包络（躯干 + 贴身肢体混入，
                由 fit_beta 的鲁棒加权处理）
      cy      : (n_bins,) 截面中心背腹偏移（颈向）
      limb_y  : 挂点区顶点的最小 y —— 肢体伸展深度观测
    """
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    idx = np.clip((x * n_bins).astype(int), 0, n_bins - 1)
    ymax = np.full(n_bins, -np.inf)
    ymin = np.full(n_bins, np.inf)
    zmax = np.full(n_bins, -np.inf)
    zmin = np.full(n_bins, np.inf)
    np.maximum.at(ymax, idx, y)
    np.minimum.at(ymin, idx, y)
    np.maximum.at(zmax, idx, z)
    np.minimum.at(zmin, idx, z)
    empty = ~np.isfinite(ymax)
    if empty.any():                     # 空 bin 用前邻填充（模板 x 均匀覆盖，极少触发）
        for i in range(1, n_bins):
            if empty[i]:
                ymax[i], ymin[i] = ymax[i - 1], ymin[i - 1]
                zmax[i], zmin[i] = zmax[i - 1], zmin[i - 1]
    ry = (ymax - ymin) / 2.0
    rz = (zmax - zmin) / 2.0
    cy = (ymax + ymin) / 2.0            # 包络中心（与 train_real.envelope 同口径）
    near_anchor = (np.abs(x - 0.24) < 0.06) | (np.abs(x - 0.70) < 0.06)
    limb_y = float(y[near_anchor].min()) if near_anchor.any() else 0.0
    return {"ry": ry, "rz": rz, "cy": cy, "limb_y": limb_y,
            "n_bins": n_bins}


def observe_template(beta: np.ndarray, n_bins: int = 32):
    """模板参数 β 的预期观测（与 observe 同口径，供拟合对齐）。"""
    verts = make_animal(beta)
    return observe(verts, n_bins)


# ----------------------------------------------------------------------
# 失配噪声（研究方案 §3.4）：结构参数覆盖不了的低频形变
# ----------------------------------------------------------------------
def mismatch_noise(V: int, seed: int, eps: float, wave_len: float = 0.18,
                   asym: float = 0.0):
    """生成沿截面径向的低频形变噪声（+ 可选左右不对称成分，供 E4 消融）。

    eps     : 形变幅度（BL 单位）
    wave_len: 空间相关长度（模拟肌肉/二态的中频结构）
    asym    : 左右不对称成分比例（z>0 / z<0 相位相反）
    返回 (V,3) 位移场 —— 由调用方乘到对应顶点块的径向方向上。
    """
    rng = np.random.default_rng(seed)
    # 低频随机场：3 个频率 × 3 个相位，定义在 x 上
    fs = np.array([0.5, 1.2, 2.5]) / wave_len * 0.18
    amp = rng.normal(size=(3, 2)) * eps / np.sqrt(3)
    x = np.linspace(0, 1, V)
    field = np.zeros(V)
    for f, (a1, a2) in zip(fs, amp):
        field += a1 * np.sin(2 * np.pi * f * x + rng.uniform(0, 2 * np.pi))
        field += a2 * np.cos(2 * np.pi * f * x * 0.7 + rng.uniform(0, 2 * np.pi))
    # 截面角度随机场（低频于角度）
    th = np.linspace(0, 2 * np.pi, V)
    asym_field = asym * eps * np.sin(th)                        # 左右反对称成分
    return field, asym_field


def apply_mismatch(verts: np.ndarray, seed: int, eps: float,
                   asym: float = 0.0) -> np.ndarray:
    """对模板顶点施加失配噪声：径向（截面内）低频形变。"""
    rng = np.random.default_rng(seed + 977)
    field, asym_field = mismatch_noise(len(verts), seed, eps, asym=asym)
    # 径向方向：截面内 (y,z) 相对中线的方向
    y, z = verts[:, 1], verts[:, 2]
    r = np.sqrt(y ** 2 + z ** 2) + 1e-9
    ry_hat, rz_hat = y / r, z / r
    radial = (ry_hat + rz_hat) / np.sqrt(2)
    disp = (field + rng.normal(0, eps * 0.3, len(verts))) * radial \
        + asym_field * rz_hat
    out = verts.copy()
    out[:, 0] += rng.normal(0, eps * 0.2, len(verts))           # 小轴向抖动
    out[:, 1:] += np.column_stack([disp * 0.7, disp * 0.7])
    return out

# -*- coding: utf-8 -*-
"""E4 消融实验（研究方案 §5）：三层结构先验逐层关闭。

| 配置 | 关闭 | 实现 |
|---|---|---|
| SP-full    | —      | 12 维对称 β（基准） |
| SP-noSym   | S3 对称 | 13 维 β（+d_side 右肢独立长度），数据带左右不对称 |
| SP-noEnv   | S2 包络 | ry/cy 自由逐 bin 观测直读，rz 无参数化先验 → 训练均值补全 |
| SP-noTopo  | S1 拓扑 | 鱼模板（l≡0）拟合四足 → 肢体整体丢失 |

对照 A（PCA）。协议同 E1（N 扫描 × 部分/全观测），数据 = 四足 +
左右不对称（d_side~U(0.03, 0.15·l)）+ eps=0.01。
预期：noSym 小样本劣化（维度+1）但能表达不对称；noEnv 在部分观测下
rz 退化为均值猜测；noTopo 系统性失败（肢体 CD 下限）。

输出 results/exp4_ablation.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import datagen
import metrics
import spaces
import uat

OUT = Path(__file__).resolve().parents[1] / "results" / "exp4_ablation.json"
NS = [4, 8, 16, 32, 64]
REPS = 5
N_TEST = 16


def gen_asym_quadruped(n, eps=0.01, seed=0):
    """四足 + 右肢缩短 d_side（真实动物的左右不对称，如惯用侧/伤后）。"""
    rng = np.random.default_rng(seed)
    verts, betas = [], []
    for i in range(n):
        beta = datagen._quad_beta(rng)
        d = rng.uniform(0.03, 0.15 * beta[6])
        beta = np.append(beta, d)
        v = uat.make_animal(beta)
        if eps > 0:
            v = uat.apply_mismatch(v, seed=seed * 1000 + i, eps=eps)
        betas.append(beta)
        verts.append(v)
    return np.array(verts), np.array(betas)


class NoSymSpace(spaces.StructSpace):
    """S3 关闭：13 维 β（右肢独立长度 d_side）。"""

    def fit(self, verts_tr):
        x0 = np.append(spaces.BETA_INIT, 0.0)
        betas = [spaces.fit_beta(uat.observe(v), x0=x0.copy())
                 for v in verts_tr]
        B = np.array(betas)
        self.mu, self.sd = B.mean(axis=0), B.std(axis=0) + 1e-3
        return self

    def project_full(self, v):
        beta = spaces.fit_beta(uat.observe(v), self.mu, self.sd,
                               x0=self.mu.copy())
        return uat.make_animal(beta)

    def project_partial(self, obs):
        beta = spaces.fit_beta(obs, self.mu, self.sd, partial=True,
                               x0=self.mu.copy())
        return uat.make_animal(beta)


class NoTopoSpace(spaces.StructSpace):
    """S1 关闭：拟合后强制 l_front=l_hind=0（鱼模板容量）。"""

    def project_full(self, v):
        beta = spaces.fit_beta(uat.observe(v), self.mu, self.sd)
        beta[6] = beta[7] = 0.0
        return uat.make_animal(beta)

    def project_partial(self, obs):
        beta = spaces.fit_beta(obs, self.mu, self.sd, partial=True)
        beta[6] = beta[7] = 0.0
        return uat.make_animal(beta)


class NoEnvSpace:
    """S2 关闭：ry/cy 观测直读（自由逐 bin），rz/肢体粗细无参数化先验。

    顶点重建以模板为载体做逐 bin 径向缩放（ry/ry0, rz/rz0）；partial 时
    rz 不可观测 → 训练集均值曲线（无椭圆律式的结构推断）。
    """

    def __init__(self):
        self.rz0 = None
        self.ry0 = None
        self.rz_mean = None
        self.limb_prior = None

    def fit(self, verts_tr):
        base = uat.make_animal(spaces.BETA_INIT)
        o0 = uat.observe(base)
        self.base = base
        self.ry0, self.rz0 = o0["ry"], o0["rz"]
        obs = [uat.observe(v) for v in verts_tr]
        self.rz_mean = np.mean([o["rz"] for o in obs], axis=0)
        # 肢体长度先验（挂点深度校正量：|limb_y| - 0.85·b(anchor)）
        self.anchor_bias = np.mean(
            [abs(o["limb_y"]) - self._b_anchor(o) for o in obs])
        return self

    def _b_anchor(self, obs):
        b = np.interp(np.argmax(obs["ry"]), np.arange(len(obs["ry"])),
                      obs["ry"])          # 近似：包络峰值处躯干半高
        return 0.85 * b

    def _rebuild(self, ry, rz, cy, l_front, l_hind):
        v = self.base.copy()
        x = v[:, 0]
        idx = np.clip((x * len(ry)).astype(int), 0, len(ry) - 1)
        sy = ry[idx] / (self.ry0[idx] + 1e-9)
        sz = rz[idx] / (self.rz0[idx] + 1e-9)
        v[:, 1] = v[:, 1] * sy + cy[idx]
        v[:, 2] = v[:, 2] * sz
        beta = spaces.BETA_INIT.copy()
        beta[6], beta[7] = np.clip(l_front, 0, 0.6), np.clip(l_hind, 0, 0.6)
        v[uat.V_BODY:] = uat.make_limbs(beta, v[:uat.V_BODY])
        return v

    def _limbs_from_obs(self, obs):
        l_f = max(0.0, abs(obs["limb_y"]) - self.anchor_bias)
        return l_f, l_f

    def project_full(self, v):
        obs = uat.observe(v)
        l_f, l_h = self._limbs_from_obs(obs)
        return self._rebuild(obs["ry"], obs["rz"], obs["cy"], l_f, l_h)

    def project_partial(self, obs):
        l_f, l_h = self._limbs_from_obs(obs)
        return self._rebuild(obs["ry"], self.rz_mean, obs["cy"], l_f, l_h)


def main():
    t0 = time.time()
    verts, betas = gen_asym_quadruped(96, eps=0.01, seed=21)
    pool, test = verts[:80], verts[80:80 + N_TEST]
    rng = np.random.default_rng(5)
    obs_test = [uat.observe(v) for v in test]

    results = {"asym_d_side_mean": float(np.mean(betas[:, 12])),
               "data": {}}
    for N in NS:
        acc = {k: {"full": [], "part": []}
               for k in ["A_pca", "SP_full", "SP_noSym", "SP_noEnv",
                         "SP_noTopo", "C_hybrid"]}
        for r in range(REPS):
            tr = pool[rng.choice(len(pool), size=N, replace=False)]
            spA = spaces.StatPCASpace(k=min(N - 1, 32)).fit(tr)
            spB = spaces.StructSpace().fit(tr)
            spN = NoSymSpace().fit(tr)
            spE = NoEnvSpace().fit(tr)
            spT = NoTopoSpace().fit(tr)
            spC = spaces.HybridSpace(k_res=min(8, N - 1)).fit(tr)
            for v, obs in zip(test, obs_test):
                for name, s in [("A_pca", spA), ("SP_full", spB),
                                ("SP_noSym", spN), ("SP_noEnv", spE),
                                ("SP_noTopo", spT), ("C_hybrid", spC)]:
                    acc[name]["full"].append(
                        metrics.chamfer(s.project_full(v), v, paired=True))
                    acc[name]["part"].append(
                        metrics.chamfer(s.project_partial(obs), v, paired=True))
        results["data"][f"N{N}"] = {
            name: {line: [float(np.mean(v)), float(np.std(v))]
                   for line, v in d.items()}
            for name, d in acc.items()}
        print(f"[N={N}] " + " ".join(
            f"{k}={np.mean(d['part']):.4f}" for k, d in results['data'][f'N{N}'].items()))

    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"E4 done in {time.time() - t0:.0f}s → {OUT}")


if __name__ == "__main__":
    main()

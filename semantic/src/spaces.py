# -*- coding: utf-8 -*-
"""SP-SMAL 三种形状空间：统计 PCA（SMAL 式）/ 结构先验（SP）/ 混合（SP+）。

三种空间共享同一接口（研究方案 §3.3）：
  fit(verts_tr)                 —— 从 N 个注册网格学习空间
  project_full(v)               —— 全观测投影（空间表示力，E1 线 i）
  project_partial(obs)          —— 侧视部分观测重建（单图抽象，E1 线 ii / E2 / E4）
                                   观测 = 截面 ry/cy 曲线 + 肢体伸展 limb_y
                                   （rz/左右不可观测，由空间先验补全）

所有空间均使用训练集估计的自身先验（A：PCA 谱；B：β 的 μ/σ；C：同 B +
残差谱），保证对照公平。

口径一致性：解析包络模型 = observe(make_animal(β))（离散化/肢体混入完全
同口径），模板生成已向量化，β 拟合结果带缓存（同网格不重复拟合）。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

import uat

N_BINS = 32
OBS_DIM = 2 * N_BINS + 1          # ry + cy + limb_y

# 残差权重尺度（各观测通道的期望噪声量级）
_W_RY, _W_CY, _W_RZ, _W_LIMB = 0.02, 0.02, 0.02, 0.05

# 默认拟合初值（平均动物；避免 x0=0 的退化形状 k_body→clip 下限）
BETA_INIT = np.array([0.20, 1.0, 0.45, 1.0, 1.0, 1.0,
                      0.30, 0.33, 0.85, 0.08, 1.2, 1.1])


def envelope_model(beta: np.ndarray, n_bins: int = N_BINS) -> dict:
    """β → 预期观测（与 uat.observe 完全同口径）。"""
    return uat.observe(uat.make_animal(beta), n_bins)


# ----------------------------------------------------------------------
# β 拟合（带缓存）
# ----------------------------------------------------------------------
_BETA_CACHE: dict = {}


def _cache_key(obs, partial, w_prior, pid):
    return (obs.get("id"), partial, round(w_prior, 4), pid)


def fit_beta(obs: dict, prior_mu=None, prior_sd=None, w_prior=0.5,
             partial: bool = False, x0=None, use_cache: bool = True,
             n_bins: int = N_BINS) -> np.ndarray:
    """观测 → β̂（鲁棒最小二乘 + MAP 先验收缩）。

    obs 可带 "id" 字段（数据生成时注入）用于缓存去重。
    partial=True 时残差只含侧视可观测通道（ry/cy/limb_y），rz 由先验补全。
    n_bins 需与 obs 的 bin 数一致（如真实标本 64 bins）。
    """
    key = _cache_key(obs, partial, w_prior,
                     id(prior_mu) if prior_mu is not None else 0)
    if use_cache and obs.get("id") is not None and key in _BETA_CACHE:
        return _BETA_CACHE[key].copy()

    if x0 is None:
        x0 = np.array(prior_mu, dtype=float) if prior_mu is not None \
            else BETA_INIT.copy()

    def residual(beta):
        m = envelope_model(beta, n_bins)
        parts = [(obs["ry"] - m["ry"]) / _W_RY,
                 (obs["cy"] - m["cy"]) / _W_CY,
                 np.atleast_1d(obs["limb_y"] - m["limb_y"]) / _W_LIMB]
        if not partial:
            parts.insert(1, (obs["rz"] - m["rz"]) / _W_RZ)
        if prior_mu is not None:
            parts.append(w_prior * (beta - prior_mu) / prior_sd)
        return np.concatenate(parts)

    r = least_squares(residual, x0, method="trf",
                      x_scale="jac", max_nfev=80, ftol=1e-3, xtol=1e-4)
    if use_cache and obs.get("id") is not None:
        _BETA_CACHE[key] = r.x
    return r.x


def obs_vector(verts: np.ndarray) -> np.ndarray:
    """顶点 → 观测向量（PCA 空间数值 Jacobian 用）。"""
    o = uat.observe(verts, N_BINS)
    return np.concatenate([o["ry"], o["cy"], [o["limb_y"]]])


def obs_from_vector(vec: np.ndarray) -> dict:
    return {"ry": vec[:N_BINS], "cy": vec[N_BINS:2 * N_BINS],
            "limb_y": float(vec[-1])}


# ----------------------------------------------------------------------
# 空间 A：统计 PCA（SMAL 式）
# ----------------------------------------------------------------------
class StatPCASpace:
    def __init__(self, k: int = 32):
        self.k = k
        self.mean = None
        self.U = None          # (D, k)
        self.sigma = None      # (k,) PCA 谱（先验）

    def fit(self, verts_tr: np.ndarray):
        X = np.asarray(verts_tr).reshape(len(verts_tr), -1)
        self.mean = X.mean(axis=0)
        Xc = X - self.mean
        # N≪D：SVD 于 (N,D)，右奇异向量 Vt[:k] 即形状基
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.k, len(verts_tr) - 1)
        self.U, self.sigma = Vt[:k].T, S[:k] / np.sqrt(max(1, len(X) - 1))
        return self

    def project_full(self, v: np.ndarray) -> np.ndarray:
        x = np.asarray(v).reshape(-1) - self.mean
        a = self.U.T @ x
        return (self.mean + self.U @ a).reshape(-1, 3)

    def project_partial(self, obs: dict) -> np.ndarray:
        """可观测约束下的贝叶斯投影：min ||O(m+Ua)-o||² + Σ (a/σ)²。"""
        o_target = np.concatenate([obs["ry"], obs["cy"], [obs["limb_y"]]])
        o0 = obs_vector(self.mean.reshape(-1, 3))
        # 数值 Jacobian dO/dα（相对谱尺度的中心差分）
        smax = max(1e-9, self.sigma.max())
        J = np.zeros((OBS_DIM, self.U.shape[1]))
        for j in range(self.U.shape[1]):
            step = 0.15 * self.sigma[j] / smax
            d = self.U[:, j] * step
            J[:, j] = (obs_vector((self.mean + d).reshape(-1, 3))
                       - obs_vector((self.mean - d).reshape(-1, 3))) / (2 * step)
        # Tikhonov：(JᵀJ + Λ) a = Jᵀ (o - o0)，Λ = w_p²·diag(1/σ²)
        Lam = np.diag((0.5 / np.maximum(self.sigma, 1e-6)) ** 2)
        A = J.T @ J + Lam + 1e-9 * np.eye(J.shape[1])
        a = np.linalg.solve(A, J.T @ (o_target - o0))
        return (self.mean + self.U @ a).reshape(-1, 3)


# ----------------------------------------------------------------------
# 空间 B：结构先验（SP）
# ----------------------------------------------------------------------
class StructSpace:
    def __init__(self):
        self.mu = None
        self.sd = None

    def fit(self, verts_tr: np.ndarray):
        betas = [fit_beta(uat.observe(v, N_BINS)) for v in verts_tr]
        B = np.array(betas)
        self.mu, self.sd = B.mean(axis=0), B.std(axis=0) + 1e-3
        return self

    def project_full(self, v: np.ndarray) -> np.ndarray:
        beta = fit_beta(uat.observe(v, N_BINS), self.mu, self.sd)
        return uat.make_animal(beta)

    def project_partial(self, obs: dict) -> np.ndarray:
        beta = fit_beta(obs, self.mu, self.sd, partial=True)
        return uat.make_animal(beta)


# ----------------------------------------------------------------------
# 空间 C：混合（结构基 + 统计残差）
# ----------------------------------------------------------------------
class HybridSpace:
    def __init__(self, k_res: int = 8):
        self.k_res = k_res
        self.struct = StructSpace()
        self.rmean = None
        self.rU = None
        self.rsigma = None

    def fit(self, verts_tr: np.ndarray):
        self.struct.fit(verts_tr)
        R = np.array([np.asarray(v).reshape(-1)
                      - uat.make_animal(fit_beta(uat.observe(v, N_BINS),
                                                 self.struct.mu, self.struct.sd)
                                        ).reshape(-1)
                      for v in verts_tr])
        self.rmean = R.mean(axis=0)
        Rc = R - self.rmean
        _, S, Vt = np.linalg.svd(Rc, full_matrices=False)
        k = min(self.k_res, len(verts_tr) - 1)
        self.rU, self.rsigma = Vt[:k].T, S[:k] / np.sqrt(max(1, len(R) - 1))
        return self

    def project_full(self, v: np.ndarray) -> np.ndarray:
        base = self.struct.project_full(v).reshape(-1)
        x = np.asarray(v).reshape(-1) - base - self.rmean
        g = self.rU.T @ x
        return (base + self.rmean + self.rU @ g).reshape(-1, 3)

    def project_partial(self, obs: dict) -> np.ndarray:
        # 残差分量的侧视可观测信息极少（低频失配主要在 rz 径向）
        # → 残差取训练集均值（条件期望），即结构解 + 系统性失配修正
        base = self.struct.project_partial(obs)
        return (base.reshape(-1) + self.rmean).reshape(-1, 3)

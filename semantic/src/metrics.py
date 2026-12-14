# -*- coding: utf-8 -*-
"""SP-SMAL 评估指标：采样 Chamfer、包络 RMSE（与 FISH-SMAL v7 同口径）。"""
from __future__ import annotations

import math

import numpy as np


def sample_points(verts: np.ndarray, n: int = 1024, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(verts), size=min(n, len(verts)), replace=True)
    return verts[idx]


def chamfer(a: np.ndarray, b: np.ndarray, n: int = 1024, seed: int = 0,
            paired: bool = False) -> float:
    """双向平均最近距离（BL 归一 —— 模板坐标系本身 x∈[0,1]）。

    paired=True：同拓扑网格用**相同采样索引**（消除采样偏置下限，
    使 CD(v,v)=0）；False：独立随机采样（跨拓扑网格，如真实标本）。
    """
    if paired:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(a), size=min(n, len(a)), replace=True)
        pa, pb = a[idx], b[idx]
    else:
        pa, pb = sample_points(a, n, seed), sample_points(b, n, seed + 1)
    d_ab = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)  # (n,n)
    return float(0.5 * (d_ab.min(axis=1).mean() + d_ab.min(axis=0).mean()))


def envelope_rmse(pred_env: np.ndarray, gt_env: np.ndarray) -> float:
    """包络曲线 RMSE（ry/rz 两分量合并，同 v7 的 ry/rz 口径）。"""
    return float(np.sqrt(((pred_env - gt_env) ** 2).mean()))


def paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    """配对 Wilcoxon 符号秩 p 值（无 scipy 依赖的正规近似，N≥20）。"""
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    n = len(d)
    if n < 5:
        return 1.0
    ranks = np.argsort(np.abs(d)).argsort() + 1.0
    w_plus = ranks[d > 0].sum()
    mu, sigma = n * (n + 1) / 4, np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w_plus - mu) / sigma
    return float(2 * (1 - 0.5 * (1 + math.erf(abs(z) / np.sqrt(2)))))

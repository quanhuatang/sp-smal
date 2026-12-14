# -*- coding: utf-8 -*-
"""SP-SMAL 仿真数据生成：β 分层采样 + 失配噪声 + 类群连续谱（研究方案 §3.4）。

三个生成器（全部同拓扑 uat.make_animal）：
  gen_fish(n, eps, seed)        鱼类群（肢体 0，鳍活跃）
  gen_quadruped(n, eps, seed)   四足类群（肢体长，鳍 0）
  gen_clade_spectrum(n, seed)   类群连续体：肢体长度 l~U(0,0.5) 全谱（E2）
"""
from __future__ import annotations

import numpy as np

import uat


def _fish_beta(rng):
    return np.array([
        rng.uniform(0.10, 0.30),    # k_body 体型谱：鳗形→高体
        rng.uniform(0.70, 1.30),    # k_head
        rng.uniform(0.25, 0.55),    # k_peduncle
        rng.uniform(0.60, 1.60),    # k_finD
        rng.uniform(0.60, 1.50),    # k_finA
        rng.uniform(0.50, 1.80),    # k_tail
        0.0, 0.0,                   # 无肢体
        rng.uniform(0.4, 1.2), 0.0, rng.uniform(0.9, 1.1), rng.uniform(0.35, 0.65),
    ])


def _quad_beta(rng):
    return np.array([
        rng.uniform(0.16, 0.32),    # k_body
        rng.uniform(0.80, 1.40),    # k_head
        rng.uniform(0.35, 0.60),    # k_peduncle
        0.0, 0.0, 0.0,              # 无鳍
        rng.uniform(0.25, 0.42),    # l_front
        rng.uniform(0.28, 0.45),    # l_hind
        rng.uniform(0.50, 1.20),    # g_limbs
        rng.uniform(0.02, 0.15),    # h_neck
        rng.uniform(1.0, 1.5),      # k_headsze
        rng.uniform(0.90, 1.80),    # k_girth（侧扁↔滚圆）
    ])


def _make_dataset(beta_fn, n, eps, seed, asym=0.0):
    """β 采样 → 网格 + 失配噪声。返回 (verts, betas)。"""
    rng = np.random.default_rng(seed)
    betas, verts = [], []
    for i in range(n):
        beta = beta_fn(rng)
        v = uat.make_animal(beta)
        if eps > 0:
            v = uat.apply_mismatch(v, seed=seed * 1000 + i, eps=eps, asym=asym)
        betas.append(beta)
        verts.append(v)
    return np.array(verts), np.array(betas)


def gen_fish(n, eps=0.0, seed=0, asym=0.0):
    return _make_dataset(_fish_beta, n, eps, seed, asym)


def gen_quadruped(n, eps=0.0, seed=0, asym=0.0):
    return _make_dataset(_quad_beta, n, eps, seed, asym)


def _clade_beta(rng):
    """类群连续体：肢体长度全谱 l~U(0,0.5)，其余形态学参数全范围。"""
    b = _quad_beta(rng)
    l = rng.uniform(0.0, 0.5)
    b[6] = l * rng.uniform(0.92, 1.0)
    b[7] = l * rng.uniform(0.95, 1.08)
    # 长肢类群配粗肢（异速生长律）
    b[8] = np.clip(0.4 + 1.6 * l + rng.uniform(-0.15, 0.15), 0.3, 2.2)
    return b


def gen_clade_spectrum(n, eps=0.0, seed=0, asym=0.0):
    return _make_dataset(_clade_beta, n, eps, seed, asym)

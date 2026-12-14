# -*- coding: utf-8 -*-
"""E1 数据效率实验（研究方案 §5）：三空间 × 全观测/侧视部分观测 两线。

协议：
  数据池   每类群 96 网格（eps 失配噪声），前 64 为训练池、后 24 固定测试集；
  N 扫描   {4,6,8,12,16,24,32,48,64}，6 个随机训练子集（reps）；
  空间     A=StatPCASpace(k=min(N-1,32)) / B=StructSpace / C=HybridSpace(k_res=8)；
  指标     留出网格重建 Chamfer（paired 采样，BL 归一）mean±std；
  预期     full 线 A 与 B 在小 N 交叉（N* 随 eps 右移）、C 全区间不劣；
           part 线 A 被可观测约束的病态压制、B/C 稳定优 2-3×。

输出 results/exp1_efficiency.json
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

OUT = Path(__file__).resolve().parents[1] / "results" / "exp1_efficiency.json"

NS = [4, 6, 8, 12, 16, 24, 32, 48, 64]
REPS = 4
N_TEST = 16
EPS_LIST = [0.005, 0.01, 0.02]
CLADES = ["fish", "quadruped"]


def run_clade(clade: str, eps: float, seed_pool: int = 1):
    gen = datagen.gen_fish if clade == "fish" else datagen.gen_quadruped
    verts, _ = gen(96, eps=eps, seed=seed_pool)
    pool, test = verts[:64], verts[80:80 + N_TEST]
    rng = np.random.default_rng(7)
    subs = [[rng.choice(len(pool), size=N, replace=False) for _ in range(REPS)]
            for N in NS]

    out = {}
    obs_test = [uat.observe(v) for v in test]
    for ni, N in enumerate(NS):
        acc = {}
        for name in ["A_pca", "B_struct", "C_hybrid", "mean"]:
            acc[name] = {"full": [], "part": []}
        for r in range(REPS):
            tr = pool[subs[ni][r]]
            spA = spaces.StatPCASpace(k=min(N - 1, 32)).fit(tr)
            spB = spaces.StructSpace().fit(tr)
            spC = spaces.HybridSpace(k_res=min(8, N - 1)).fit(tr)
            mean_v = tr.mean(axis=0)
            for ti, (v, obs) in enumerate(zip(test, obs_test)):
                for name, s in [("A_pca", spA), ("B_struct", spB),
                                ("C_hybrid", spC)]:
                    acc[name]["full"].append(
                        metrics.chamfer(s.project_full(v), v, paired=True))
                    acc[name]["part"].append(
                        metrics.chamfer(s.project_partial(obs), v, paired=True))
                acc["mean"]["full"].append(
                    metrics.chamfer(mean_v, v, paired=True))
        out[f"N{N}"] = {
            name: {line: [float(np.mean(v)), float(np.std(v))]
                   for line, v in d.items()}
            for name, d in acc.items()}
        print(f"  [{clade} eps={eps}] N={N}: "
              + " ".join(f"{k}={np.mean(d['part']):.4f}"
                         for k, d in out[f'N{N}'].items() if k != 'mean'))
    return out


def main():
    t0 = time.time()
    results = {}
    for clade in CLADES:
        results[clade] = {}
        for eps in EPS_LIST:
            results[clade][f"eps{eps}"] = run_clade(clade, eps)
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"E1 done in {time.time() - t0:.0f}s → {OUT}")


if __name__ == "__main__":
    main()

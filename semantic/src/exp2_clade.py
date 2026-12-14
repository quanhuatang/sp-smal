# -*- coding: utf-8 -*-
"""E2 跨类群外推实验（研究方案 §5）：类群连续谱上的分布内外对照。

协议：
  数据      类群连续体（肢体长度 l~U(0,0.5) 全谱 + 异速律粗肢），eps=0.01；
  训练分布  l ≤ 0.25（鱼-蜥蜴谱），N=48；
  测试      分布内（l≤0.25 留出 16）/ 分布外（l>0.25 犬-鹿谱 16）；
  空间      A/B/C 同 E1；
  预期      A 的 PCA 基不含长肢方差方向 → 分布外崩溃；
            B 的肢体参数天然覆盖全值域 → 外推平缓；
            C 居中（残差 PCA 失效但结构基仍有效）。

输出 results/exp2_clade.json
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

OUT = Path(__file__).resolve().parents[1] / "results" / "exp2_clade.json"


def main():
    t0 = time.time()
    verts, betas = datagen.gen_clade_spectrum(180, eps=0.01, seed=11)
    l_mid = 0.5 * (betas[:, 6] + betas[:, 7])
    tr_mask = l_mid <= 0.25
    idx = np.arange(len(verts))
    rng = np.random.default_rng(3)
    tr_idx = rng.choice(idx[tr_mask], size=48, replace=False)
    rest = np.setdiff1d(idx[tr_mask], tr_idx)
    in_idx = rng.choice(rest, size=16, replace=False)
    out_idx = rng.choice(idx[~tr_mask], size=16, replace=False)

    tr = verts[tr_idx]
    spA = spaces.StatPCASpace(k=32).fit(tr)
    spB = spaces.StructSpace().fit(tr)
    spC = spaces.HybridSpace(k_res=8).fit(tr)

    results = {"train_n": int(len(tr)),
               "train_l_range": [float(l_mid[tr_idx].min()),
                                 float(l_mid[tr_idx].max())],
               "test_in_l_range": [float(l_mid[in_idx].min()),
                                   float(l_mid[in_idx].max())],
               "test_out_l_range": [float(l_mid[out_idx].min()),
                                    float(l_mid[out_idx].max())]}
    for tag, tidx in [("in_dist", in_idx), ("out_dist", out_idx)]:
        acc = {}
        for name in ["A_pca", "B_struct", "C_hybrid", "mean"]:
            acc[name] = {"full": [], "part": []}
        for i in tidx:
            v, obs = verts[i], uat.observe(verts[i])
            for name, s in [("A_pca", spA), ("B_struct", spB),
                            ("C_hybrid", spC)]:
                acc[name]["full"].append(
                    metrics.chamfer(s.project_full(v), v, paired=True))
                acc[name]["part"].append(
                    metrics.chamfer(s.project_partial(obs), v, paired=True))
            acc["mean"]["full"].append(metrics.chamfer(tr.mean(0), v, paired=True))
        results[tag] = {name: {line: [float(np.mean(v)), float(np.std(v))]
                               for line, v in d.items()}
                        for name, d in acc.items()}
        print(f"[{tag}] " + " ".join(
            f"{k}: full={np.mean(d['full']):.4f} part={np.mean(d['part']):.4f}"
            for k, d in results[tag].items()))

    # 肢体长度恢复精度（B 空间的外推能力直接证据）
    l_hat = []
    for i in out_idx:
        beta = spaces.fit_beta(uat.observe(verts[i]), spB.mu, spB.sd)
        l_hat.append(0.5 * (np.clip(beta[6], 0, 0.6) + np.clip(beta[7], 0, 0.6)))
    l_true = l_mid[out_idx]
    results["limb_recovery_out"] = {
        "true_mean": float(l_true.mean()), "hat_mean": float(np.mean(l_hat)),
        "corr": float(np.corrcoef(l_true, l_hat)[0, 1]),
        "rmse": float(np.sqrt(np.mean((np.array(l_hat) - l_true) ** 2)))}
    print("limb recovery (out):", results["limb_recovery_out"])

    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"E2 done in {time.time() - t0:.0f}s → {OUT}")


if __name__ == "__main__":
    main()

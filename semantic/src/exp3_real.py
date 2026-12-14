# -*- coding: utf-8 -*-
"""E3 真实标本实验（研究方案 §5）：53 条鱼 LOPO，空间构造对照。

对接 FISH-SMAL 既有管线（fishsmal/systems）：
  load_dataset / align_fish / envelope / reconstruct / eval_mesh —— 数据与评估；
  v5_feats(color_scal_shade) + PLS —— v7 单图特征与回归头（主方法原配置）。

两条线（LOPO 53 折）：
  (i)  空间表示力：真值包络 → 各空间投影 → 重建 env → eval_full；
  (ii) 单图端到端：照片特征 X → PLS 回归到各空间系数 → env → eval_full。

空间对照（同一数据、同一协议）：
  B0_mean   均值包络（基线，v7 报告的 B0=0.0222）
  E_PCA     包络 PCA k=10（v7 形状空间 —— 统计式）
  SP        结构先验空间（6 维形态学 β 的解析包络模型）
  SP_res    SP + 残差 PCA k=6（混合式）

输出 results/exp3_real.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEMANTIC = HERE.parent
ROOT = SEMANTIC.parent
sys.path.insert(0, str(ROOT / "fishsmal" / "systems"))
sys.path.insert(0, str(HERE))

import train_real as TR                     # noqa: E402
import train_real_v4 as V4M                 # noqa: E402
import uat                                  # noqa: E402
import spaces                               # noqa: E402

OUT = SEMANTIC / "results" / "exp3_real.json"
N_BINS_R = TR.CONFIG["n_bins"]              # 64（真实包络 bin 数）
N_BINS_M = spaces.N_BINS                    # 32（模型/仿真线 bin 数）


def _resample(curve: np.ndarray, n_out: int) -> np.ndarray:
    """bin 曲线性重采样（bin 中心均匀网格插值）。"""
    m = len(curve)
    x_old = (np.arange(m) + 0.5) / m
    x_new = (np.arange(n_out) + 0.5) / n_out
    return np.interp(x_new, x_old, curve)


def env_to_model_bins(env: np.ndarray) -> np.ndarray:
    """真实包络 (4,64) → 模型域 (4,32)。"""
    return np.stack([_resample(env[i], N_BINS_M) for i in range(4)])


def env_to_obs(env_m: np.ndarray) -> dict:
    """模型域包络 (4,32) → obs dict（鱼无肢体，limb_y 用贴身估计）。"""
    return {"ry": env_m[0], "rz": env_m[1], "cy": env_m[2],
            "limb_y": float(-0.85 * env_m[0].max())}


def model_to_env(beta: np.ndarray, n_bins: int = N_BINS_R) -> np.ndarray:
    """结构参数 β → 真实口径包络 (4, n_bins)。模型域 32 bins 插值输出。"""
    m = spaces.envelope_model(beta, N_BINS_M)
    env = np.zeros((4, n_bins))
    env[0] = _resample(m["ry"], n_bins)
    env[1] = _resample(m["rz"], n_bins)
    env[2] = _resample(m["cy"], n_bins)
    return env


def fit_beta_env(env: np.ndarray, mu=None, sd=None) -> np.ndarray:
    """真实包络 (4,64) → β̂（内部降到模型域 32 bins 拟合）。"""
    return spaces.fit_beta(env_to_obs(env_to_model_bins(env)), mu, sd)


def eval_env(pred_env, gt_env, gt_pts) -> dict:
    return V4M.eval_full(pred_env, gt_env, gt_pts)


def main():
    t0 = time.time()
    import cv2
    samples = TR.load_dataset()
    n = len(samples)
    envs = np.stack([s["env"] for s in samples])
    flat = envs.reshape(n, -1)
    # 注入 v7 特征所需的 shading 剖面（同 train_real_v4 main 的加载方式）
    for s in samples:
        img = cv2.imread(str(TR.DATASET / f"images/{s['sid']}.jpg"))
        if img is None:
            img = TR.imread_cn(TR.DATASET / f"images/{s['sid']}.jpg")
        mask = cv2.imread(str(TR.DATASET / f"masks/{s['sid']}.png"),
                          cv2.IMREAD_GRAYSCALE)
        s["_shade"] = V4M.shading_profile_abs(img, mask)
    X = np.stack([V4M.v5_feats(s, "color_scal_shade") for s in samples])
    print(f"loaded {n} samples, feats {X.shape}")

    res = {m: {"CD": [], "F": [], "morph": [], "ry": [], "rz": []}
           for m in ["B0_mean", "E_PCA", "SP", "SP_res"]}
    res_e2e = {m: {"CD": [], "F": [], "morph": [], "ry": [], "rz": []}
               for m in ["B0_mean", "E_PCA", "SP", "SP_res"]}

    for i in range(n):
        tr = [j for j in range(n) if j != i]
        env_tr, env_gt = envs[tr], envs[i]
        gt_pts = samples[i]["gt"]

        # --- 各空间拟合 ---
        mean_env = env_tr.mean(axis=0)
        pca = TR.pca_fit(flat[tr], TR.CONFIG["pca_k"])
        betas_tr = np.array([fit_beta_env(e) for e in env_tr])
        mu, sd = betas_tr.mean(axis=0), betas_tr.std(axis=0) + 1e-3
        # SP 残差 PCA：各训练 env - SP 重建 的残差
        res_tr = env_tr - np.stack([model_to_env(b) for b in betas_tr])
        rflat = res_tr.reshape(n - 1, -1)
        rpca = TR.pca_fit(rflat, 6)

        # --- (i) 空间表示力 ---
        beta_hat = fit_beta_env(env_gt, mu, sd)
        sp_env = model_to_env(beta_hat)
        rres = (env_gt - sp_env).reshape(1, -1)
        spres_env = sp_env + TR.pca_decode(rpca, TR.pca_encode(rpca, rres[0])
                                          ).reshape(4, N_BINS_R)
        e_env = TR.pca_decode(pca, TR.pca_encode(pca, flat[i])
                             ).reshape(4, N_BINS_R)
        for m, pe in [("B0_mean", mean_env), ("E_PCA", e_env),
                      ("SP", sp_env), ("SP_res", spres_env)]:
            r = eval_env(pe, env_gt, gt_pts)
            for k_ in r:
                res[m][k_].append(r[k_])

        # --- (ii) 单图端到端（PLS 回归到各空间系数） ---
        A_tr = np.stack([TR.pca_encode(pca, flat[j]) for j in tr])
        Xtr, Xte = X[tr], X[i]
        d_hat = V4M._pls_cv(Xtr, A_tr, Xte)                      # E_PCA 系数
        e2e_env = TR.pca_decode(pca, d_hat).reshape(4, N_BINS_R)
        b_hat = V4M._pls_cv(Xtr, betas_tr, Xte)                  # SP 系数
        sp2_env = model_to_env(b_hat)
        rb_tr = np.stack([TR.pca_encode(rpca, rflat[t]) for t in range(n - 1)])
        d2_hat = V4M._pls_cv(Xtr, rb_tr, Xte)                    # SP_res 残差系数
        sp2res_env = model_to_env(b_hat) + TR.pca_decode(
            rpca, d2_hat).reshape(4, N_BINS_R)
        for m, pe in [("B0_mean", mean_env), ("E_PCA", e2e_env),
                      ("SP", sp2_env), ("SP_res", sp2res_env)]:
            r = eval_env(pe, env_gt, gt_pts)
            for k_ in r:
                res_e2e[m][k_].append(r[k_])

    def summarize(d):
        out = {}
        for m, rr in d.items():
            morph = np.stack(rr["morph"])
            out[m] = {"CD": round(float(np.mean(rr["CD"])), 5),
                      "CD_std": round(float(np.std(rr["CD"])), 5),
                      "F@0.05": round(float(np.mean(rr["F"])), 4),
                      "ry_RMSE": round(float(np.mean(rr["ry"])), 5),
                      "rz_RMSE": round(float(np.mean(rr["rz"])), 5)}
            rr["morph"] = morph
        return out

    summary = {"representation": summarize(res),
               "end_to_end": summarize(res_e2e),
               "n": n}

    # --- (iii) 少分子采样协议：真实数据上的样本效率曲线 ---
    # 每次抽 N_sub 个训练样本，在其余样本上评估端到端重建（SP vs E_PCA vs
    # SP_res vs B0），5 次重复 —— 真实数据版 E1 交叉点验证。
    rng = np.random.default_rng(42)
    subs_res = {}
    for N_sub in [8, 16, 32]:
        acc = {m: {"CD": [], "ry": [], "rz": []}
               for m in ["B0_mean", "E_PCA", "SP", "SP_res"]}
        for rep in range(5):
            tr_sub = rng.choice(n, size=N_sub, replace=False)
            te = np.setdiff1d(np.arange(n), tr_sub)[:12]
            env_tr_s = envs[tr_sub]
            mean_s = env_tr_s.mean(axis=0)
            pca_s = TR.pca_fit(flat[tr_sub], min(TR.CONFIG["pca_k"], N_sub - 1))
            betas_s = np.array([fit_beta_env(e) for e in env_tr_s])
            mu_s, sd_s = betas_s.mean(axis=0), betas_s.std(axis=0) + 1e-3
            res_s = env_tr_s - np.stack([model_to_env(b) for b in betas_s])
            rpca_s = TR.pca_fit(res_s.reshape(N_sub, -1), min(6, N_sub - 1))
            A_tr_s = np.stack([TR.pca_encode(pca_s, flat[j]) for j in tr_sub])
            rb_tr_s = np.stack([TR.pca_encode(rpca_s, res_s[t].reshape(-1))
                                for t in range(N_sub)])
            for i in te:
                gt_pts = samples[i]["gt"]
                d_hat = V4M._pls_cv(X[tr_sub], A_tr_s, X[i])
                e2e_env = TR.pca_decode(pca_s, d_hat).reshape(4, N_BINS_R)
                b_hat = V4M._pls_cv(X[tr_sub], betas_s, X[i])
                sp2_env = model_to_env(b_hat)
                d2_hat = V4M._pls_cv(X[tr_sub], rb_tr_s, X[i])
                sp2res_env = model_to_env(b_hat) + TR.pca_decode(
                    rpca_s, d2_hat).reshape(4, N_BINS_R)
                for m, pe in [("B0_mean", mean_s), ("E_PCA", e2e_env),
                              ("SP", sp2_env), ("SP_res", sp2res_env)]:
                    r = eval_env(pe, envs[i], gt_pts)
                    for k_ in ("CD", "ry", "rz"):
                        acc[m][k_].append(r[k_])
        subs_res[f"N{N_sub}"] = {
            m: {k_: round(float(np.mean(v)), 5) for k_, v in d.items()}
            for m, d in acc.items()}
        print(f"[subsample N={N_sub}]",
              {m: d["CD"] for m, d in subs_res[f"N{N_sub}"].items()})
    summary["subsample_e2e"] = subs_res
    # 配对 Wilcoxon（SP vs E_PCA）
    from scipy.stats import wilcoxon
    for tag, d in [("representation", res), ("end_to_end", res_e2e)]:
        try:
            stat, p = wilcoxon(d["E_PCA"]["CD"], d["SP"]["CD"])
            summary[tag]["wilcoxon_EPCA_vs_SP_p"] = round(float(p), 5)
        except ValueError:
            pass
    OUT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "n"},
                     indent=1, ensure_ascii=False))
    print(f"E3 done in {time.time() - t0:.0f}s → {OUT}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""SP-SMAL 论文图生成（输出 semantic/figs/）。

设计规范（dataviz）：三空间固定分类色序（蓝/橙/青，已通过 CVD 验证：
worst ΔE 9.2），均值基线灰；2px 细线；曲线末端直接标签；抑制网格；
单轴原则（误差-N 曲线不双轴）。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent / "figs"
RESULTS = HERE.parent / "results"

# 分类色（palette.md 默认序，validator PASS；aqua 对比度 WARN → 图内直接标签补偿）
C_A, C_B, C_C, C_MEAN = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a94"
LABELS = {"A_pca": "A 统计PCA（SMAL式）", "B_struct": "B 结构先验（SP）",
          "C_hybrid": "C 混合（SP+）", "mean": "均值基线"}
COLORS = {"A_pca": C_A, "B_struct": C_B, "C_hybrid": C_C, "mean": C_MEAN}

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "sans-serif"],
    "font.size": 9, "axes.linewidth": 0.6, "axes.edgecolor": "#c9c9c2",
    "axes.grid": True, "grid.color": "#e8e8e2", "grid.linewidth": 0.5,
    "xtick.color": "#6b6b65", "ytick.color": "#6b6b65",
    "figure.dpi": 200, "savefig.bbox": "tight",
})


def _line(ax, xs, ys, key, label=None, ls="-", marker="o", ms=3):
    ax.plot(xs, ys, ls, color=COLORS[key], linewidth=1.6, marker=marker,
            markersize=ms, label=label or LABELS[key], zorder=3)


def _endlabel(ax, x, y, key, dy=0):
    ax.annotate(LABELS[key].split("（")[0], (x, y), textcoords="offset points",
                xytext=(6, dy), fontsize=8, color=COLORS[key])


# ----------------------------------------------------------------------
# Fig 2：E1 数据效率曲线（2×2：full/partial × fish/quad，eps=0.01）
# ----------------------------------------------------------------------
def fig2(results):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.9), sharex=True)
    for ci, clade in enumerate(["fish", "quadruped"]):
        data = results[clade]["eps0.01"]
        ns = sorted(int(k[1:]) for k in data)
        for ri, line in enumerate(["full", "part"]):
            ax = axes[ri, ci]
            for key in ["A_pca", "B_struct", "C_hybrid", "mean"]:
                if key == "mean" and line == "part":
                    continue          # 均值基线无 partial 投影（协议设计）
                ys = [data[f"N{n}"][key][line][0] for n in ns]
                es = [data[f"N{n}"][key][line][1] for n in ns]
                ls = ":" if key == "mean" else "-"
                mk = "s" if key == "mean" else "o"
                _line(ax, ns, ys, key, ls=ls, marker=mk)
                ax.fill_between(ns, np.array(ys) - es, np.array(ys) + es,
                                color=COLORS[key], alpha=0.12, linewidth=0)
                if key == "A_pca":   # 选择性末端直接标签（B/C 靠图例）
                    dy = -3 if line == "part" else 3   # part 线 A 最高、full 线最低
                    ax.annotate("A 统计PCA", (ns[-1], ys[-1]),
                                textcoords="offset points", xytext=(5, dy),
                                fontsize=7.5, color=COLORS[key], ha="left")
            ax.set_yscale("log")
            ax.set_title(f"{'鱼' if clade=='fish' else '四足'} · "
                         f"{'全观测投影' if line=='full' else '侧视部分观测（单图抽象）'}",
                         fontsize=9)
            if ri == 1:
                ax.set_xlabel("注册训练数 N")
            if ci == 0:
                ax.set_ylabel("留出重建 Chamfer (BL)")
            ax.set_xlim(2.5, 96)          # 右侧留白容纳末端标签
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=7.5,
               frameon=False, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(top=0.90)
    fig.savefig(FIGS / "fig2_efficiency.png")
    plt.close(fig)


# ----------------------------------------------------------------------
# Fig 2c：交叉点分析（eps 扫描，四足 partial 线）
# ----------------------------------------------------------------------
def fig2c(results):
    fig, ax = plt.subplots(figsize=(3.9, 3.2))
    eps_styles = {0.005: (0, "-"), 0.01: (1, "--"), 0.02: (2, ":")}
    for key in ["A_pca", "B_struct"]:
        for eps, (shade, ls) in eps_styles.items():
            data = results["quadruped"][f"eps{eps}"]
            ns = sorted(int(k[1:]) for k in data)
            ys = [data[f"N{n}"][key]["part"][0] for n in ns]
            c = COLORS[key]
            ax.plot(ns, ys, ls, color=c, linewidth=1.5 - 0.3 * shade,
                    marker="o", markersize=2.5,
                    label=f"{LABELS[key].split('（')[0]} ε={eps}")
    ax.set_yscale("log")
    ax.set_xlabel("注册训练数 N")
    ax.set_ylabel("留出重建 Chamfer (BL)")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=6.8, frameon=False,
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995),
               columnspacing=0.8, handlelength=1.7)
    fig.subplots_adjust(top=0.84)
    fig.savefig(FIGS / "fig2c_crossover.png")
    plt.close(fig)


# ----------------------------------------------------------------------
# Fig 3：E2 跨类群外推（分组柱状）
# ----------------------------------------------------------------------
def fig3(res):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, line in zip(axes, ["full", "part"]):
        keys = ["A_pca", "B_struct", "C_hybrid"]
        xs = np.arange(len(keys))
        w = 0.36
        for off, tag, color in [(-w / 2, "in_dist", "#6b6b65"),
                                (w / 2, "out_dist", "#d95926")]:
            ys = [res[tag][k][line][0] for k in keys]
            es = [res[tag][k][line][1] for k in keys]
            ax.bar(xs + off, ys, w * 0.92, color=color,
                   label={"in_dist": "分布内（l≤0.25）",
                          "out_dist": "分布外（l>0.25）"}[tag],
                   yerr=es, error_kw={"linewidth": 0.7}, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(["A 统计PCA", "B 结构先验", "C 混合"], fontsize=8)
        ax.set_title("全观测投影" if line == "full" else "侧视部分观测", fontsize=9)
        ax.set_ylabel("Chamfer (BL)")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7.5,
               frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(top=0.84)
    fig.savefig(FIGS / "fig3_clade.png")
    plt.close(fig)


# ----------------------------------------------------------------------
# Fig 4：E4 消融（partial 线，四足不对称数据）
# ----------------------------------------------------------------------
def fig4(res):
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    data = res["data"]
    ns = sorted(int(k[1:]) for k in data)
    keys = ["A_pca", "SP_full", "SP_noSym", "SP_noEnv", "SP_noTopo", "C_hybrid"]
    names = {"A_pca": "A 统计PCA", "SP_full": "SP-full（基准）", "SP_noSym": "SP-无对称",
             "SP_noEnv": "SP-无包络先验", "SP_noTopo": "SP-无拓扑先验", "C_hybrid": "C 混合"}
    sp_colors = {"SP_full": C_B, "SP_noSym": "#eda100", "SP_noEnv": "#6250d6",
                 "SP_noTopo": "#e34948"}
    styles = {"A_pca": ("-", C_A), "C_hybrid": ("-", C_C)}
    endtag = {"SP_noTopo": 4, "SP_noEnv": 3}      # 仅末端分离度足够的线直接标注
    for key in keys:
        ls, c = styles.get(key, ("--", sp_colors.get(key, "#666")))
        ys = [data[f"N{n}"][key]["part"][0] for n in ns]
        ax.plot(ns, ys, ls, color=c, linewidth=1.5, marker="o", markersize=2.8,
                label=names[key])
        if key in endtag:
            ax.annotate(names[key], (ns[-1], ys[-1]), textcoords="offset points",
                        xytext=(5, endtag[key]), fontsize=7, color=c, ha="left")
    ax.set_yscale("log")
    ax.set_xlim(2.5, 80)
    ax.set_xlabel("注册训练数 N")
    ax.set_ylabel("Chamfer (BL)")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=6.8, frameon=False,
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995),
               columnspacing=0.9, handlelength=1.6)
    fig.subplots_adjust(top=0.86)
    fig.savefig(FIGS / "fig4_ablation.png")
    plt.close(fig)


# ----------------------------------------------------------------------
# Fig 1：UAT 模板与三层先验示意（侧视/俯视轮廓 + 类群谱）
# ----------------------------------------------------------------------
def fig1():
    import uat
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    betas = {
        "鱼形（l=0）": np.array([0.18, 1.0, 0.35, 1.2, 1.0, 1.3, 0, 0, 0.8, 0, 1.0, 0.5]),
        "蜥蜴形（l=0.15）": np.array([0.20, 1.1, 0.45, 0, 0, 0.2, 0.15, 0.16, 0.7, 0.04, 1.15, 1.2]),
        "犬形（l=0.38）": np.array([0.26, 1.2, 0.55, 0, 0, 0.2, 0.36, 0.40, 1.1, 0.10, 1.35, 1.6]),
    }
    cols = [C_B, "#eda100", C_A]
    ax = axes[0]
    for (name, b), c in zip(betas.items(), cols):
        v = uat.make_animal(b)
        ax.scatter(v[:, 0], v[:, 1], s=0.4, color=c, label=name, alpha=0.8)
    ax.set_xlabel("x（主轴）")
    ax.set_ylabel("y（背腹）")
    ax.set_title("统一模板侧视：类群连续谱（同拓扑）", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax = axes[1]
    for (name, b), c in zip(betas.items(), cols):
        v = uat.make_animal(b)
        ax.scatter(v[:, 0], v[:, 2], s=0.4, color=c, alpha=0.8)
    ax.set_xlabel("x（主轴）")
    ax.set_ylabel("z（左右）")
    ax.set_title("俯视：躯干宽度谱 + 四肢伸展", fontsize=9)
    fig.savefig(FIGS / "fig1_template.png")
    plt.close(fig)


def main():
    FIGS.mkdir(exist_ok=True)
    fig1()
    e1 = json.loads((RESULTS / "exp1_efficiency.json").read_text(encoding="utf-8"))
    fig2(e1)
    fig2c(e1)
    e2 = json.loads((RESULTS / "exp2_clade.json").read_text(encoding="utf-8"))
    fig3(e2)
    e4 = json.loads((RESULTS / "exp4_ablation.json").read_text(encoding="utf-8"))
    fig4(e4)
    print("figures →", FIGS)


if __name__ == "__main__":
    main()

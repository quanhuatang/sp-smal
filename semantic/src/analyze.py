# -*- coding: utf-8 -*-
"""SP-SMAL 结果分析：从 results/*.json 提取论文表格数字。

输出：
  - E1 交叉点 N*（A 与 B 的 part/full 线首次交叉的 N）与优势比；
  - E2 分布内外衰减比；
  - E4 消融排序；
  - 汇总 semantic/results/summary.json（论文表格直接引用）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def e1_analysis():
    d = json.loads((RESULTS / "exp1_efficiency.json").read_text(encoding="utf-8"))
    out = {}
    for clade in d:
        for eps_tag, data in d[clade].items():
            ns = sorted(int(k[1:]) for k in data)
            for line in ["full", "part"]:
                ya = [data[f"N{n}"]["A_pca"][line][0] for n in ns]
                yb = [data[f"N{n}"]["B_struct"][line][0] for n in ns]
                yc = [data[f"N{n}"]["C_hybrid"][line][0] for n in ns]
                # 交叉点：A 首次优于 B 的最小 N（无则 None）
                cross = next((n for n, a, b in zip(ns, ya, yb) if a < b), None)
                ratio = yb[0] / ya[0] if ya[0] > 0 else float("nan")
                key = f"{clade}/{eps_tag}/{line}"
                out[key] = {
                    "A@N4": round(ya[0], 5), "B@N4": round(yb[0], 5),
                    "C@N4": round(yc[0], 5),
                    "A@N64": round(ya[-1], 5), "B@N64": round(yb[-1], 5),
                    "C@N64": round(yc[-1], 5),
                    "B/A_advantage@N4": round(ratio, 2) if line == "part" else round(1 / ratio, 2) if ratio else None,
                    "crossover_N(A<B)": cross,
                }
    return out


def e2_analysis():
    d = json.loads((RESULTS / "exp2_clade.json").read_text(encoding="utf-8"))
    out = {}
    for line in ["full", "part"]:
        for k in ["A_pca", "B_struct", "C_hybrid"]:
            i, o = d["in_dist"][k][line][0], d["out_dist"][k][line][0]
            out[f"{k}/{line}"] = {"in": round(i, 5), "out": round(o, 5),
                                  "degrade": round(o / i, 2)}
    out["limb_recovery"] = d.get("limb_recovery_out", {})
    return out


def e4_analysis():
    d = json.loads((RESULTS / "exp4_ablation.json").read_text(encoding="utf-8"))
    data = d["data"]
    ns = sorted(int(k[1:]) for k in data)
    out = {}
    for n in [ns[0], ns[len(ns) // 2], ns[-1]]:
        row = {k: round(data[f"N{n}"][k]["part"][0], 5) for k in data[f"N{n}"]}
        out[f"N{n}_part"] = dict(sorted(row.items(), key=lambda kv: kv[1]))
    return out


def e3_analysis():
    d = json.loads((RESULTS / "exp3_real.json").read_text(encoding="utf-8"))
    return {k: d[k] for k in ["representation", "end_to_end", "subsample_e2e"]
            if k in d}


def main():
    summary = {"e1": e1_analysis(), "e2": e2_analysis(), "e4": e4_analysis(),
               "e3": e3_analysis()}
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

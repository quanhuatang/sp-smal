# -*- coding: utf-8 -*-
"""SP-SMAL 实验总入口：E1 数据效率 → E2 跨类群 → E4 消融 → E3 真实标本
→ 图表生成。各实验独立可重跑（幂等，结果落 semantic/results/）。"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = ["exp1_efficiency.py", "exp2_clade.py", "exp4_ablation.py",
        "exp3_real.py"]


def main():
    t0 = time.time()
    for exp in EXPS:
        out = HERE.parent / "results" / (exp.split("_")[0] + ".json")
        print(f"\n===== {exp} =====")
        r = subprocess.run([sys.executable, str(HERE / exp)])
        if r.returncode != 0:
            print(f"[WARN] {exp} exited {r.returncode}")
    subprocess.run([sys.executable, str(HERE / "viz.py")])
    print(f"\nall done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

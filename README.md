# SP-SMAL：结构先验驱动的动物参数化形状空间

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

以目标先验知识（动物结构）改进 SMAL：把结构知识分解为**拓扑 / 包络 / 对称**三层先验，
显式注入形状空间构造，与 SMAL 式统计 PCA 空间做系统对照——数据效率、单图部分观测、
跨类群外推三轴 + 53 条真实鱼标本验证。

## 核心主张

SMAL 家族的形状空间自 SMAL（CVPR 2017）以来沿袭"注册扫描的顶点统计"构造范式：
结构知识只隐含在训练数据里，必须"被足够多的扫描统计出来"。本项目把结构知识
显式写进形状空间，系统回答三个问题：

| 问题 | 实验 | 结论 |
|---|---|---|
| **Q1 数据效率**：结构先验能替代多少注册数据？ | E1 | 少样本区间（N < N* ≈ 4–8）结构空间以 12 维参数保持优势，统计空间需 1.5–3 倍样本 |
| **Q2 跨类群泛化**：类群参数化能否外推？ | E2 | 全观测下线性 PCA 外推稳健；脆弱性集中于分布外 × 部分观测组合（统计空间退化 2.6×，混合空间最优） |
| **Q3 先验失配代价**：失配 vs 样本复杂度如何权衡？ | E1/E4 | 理论交叉点 N* ≈ kσ²/δ² 被实验证实；拓扑先验是表达能力硬上限（消融退化 6.2×） |

**单图侧视部分观测（主结论）**：体宽不可观测时，统计空间的协方差外推病态，
误差为结构空间的 2.2–3.2 倍且不随样本量消失（N=4–64 全区间不反超）；
结构先验将不可观测分量锚定在解剖学包络律上，是唯一稳定的解。

**真实标本（E3）**：53 条鱼 LOPO 验证中，混合空间（结构基 + 统计残差）四指标
全面最优（rz RMSE 较纯统计空间再降 15%）；纯结构空间在单类群 + 全观测 + N=52≫N*
设定下让位于统计空间——恰为理论预言的统计优势区，实测与理论边界一致。

## 三层结构先验与三种空间

```
S1 拓扑先验：统一骨架 = 主轴脊柱链 + 类群参数化侧肢链
             （肢体长度趋 0 退化为鱼形——鱼与四足是同一模板的参数特例）
S2 包络先验：躯干形状 = 沿主轴的低维截面包络函数（6 维形态学参数 β 生成）
S3 对称先验：双侧对称硬约束（左右肢体共享参数，维度减半）

空间 A（统计，SMAL 式）：注册顶点 PCA
空间 B（结构，SP）     ：形态学参数 β 的解析映射（p=12 ≪ k）
空间 C（混合，SP+）    ：结构基 + 残差 PCA
```

理论（命题 1）：线性形状空间留出误差分解——统计空间付出样本复杂度 O(k/N)，
结构空间付出固定先验失配 δ²，交叉于 N* ≈ kσ²/δ²。

## 仓库结构

```
sp-smal/
├── semantic/
│   ├── src/                    # 全部实验代码（Python + numpy/scipy/sklearn）
│   │   ├── uat.py              #   统一动物模板（UAT）：鱼-蜥蜴-犬连续参数谱
│   │   ├── spaces.py           #   三种形状空间构造（A 统计 / B 结构 / C 混合）
│   │   ├── datagen.py          #   受控数据生成（失配噪声 ε + 类群连续谱）
│   │   ├── metrics.py          #   Chamfer / F-score / 逐截面 ry·rz RMSE
│   │   ├── exp1_efficiency.py  #   E1 数据效率（N 扫描 × ε × 全/部分观测）
│   │   ├── exp2_clade.py       #   E2 跨类群外推（训练鱼-蜥蜴谱，测试犬-鹿谱）
│   │   ├── exp3_real.py        #   E3 真实标本（53 条鱼 LOPO，依赖 FISH-53 数据集）
│   │   ├── exp4_ablation.py    #   E4 消融（拓扑/包络/对称逐层关闭）
│   │   ├── viz.py / analyze.py #   图表与统计汇总
│   │   └── run_all.py          #   一键复现 E1–E4
│   ├── results/                # 全部实验结果（JSON）
│   ├── figs/                   # 论文图（模板/效率曲线/外推/消融）
│   └── docs/                   # 研究方案 + 论文全文（中文 + 英文 CVMJ 投稿版）
├── README.md
└── LICENSE
```

## 复现

```bash
cd semantic/src
python run_all.py     # E1–E4 全部实验（约 70 分钟，结果落 semantic/results/）
python exp3_real.py   # E3 真实标本（需 FISH-53 数据集，见下）
```

E3 依赖的 FISH-53 数据集（53 对「三维扫描 + 侧视照片」）见配套仓库
[fish53-reconstruction](https://github.com/quanhuatang/fish53-reconstruction)（CC BY 4.0）。

## 与前置项目的关系

- **FISH-SMAL**（fish53-reconstruction）：鱼类工程实现与真实标本验证——
  单图重建系统、十轮失效诊断驱动迭代（v3→v10）；
- **SP-SMAL**（本仓库）：把其中的"结构先验 vs 统计先验"经验抽象为形状空间
  构造范式的通用方法论研究（受控对照 + 理论 + 边界刻画）。

## 引用

```bibtex
@misc{tang2026spsmal,
  title  = {Structure-Prior Animal Shape Spaces: A Systematic Study of Data
            Efficiency and Cross-Clade Generalization},
  author = {Tang, Quanhua},
  year   = {2026},
  url    = {https://github.com/quanhuatang/sp-smal}
}
```

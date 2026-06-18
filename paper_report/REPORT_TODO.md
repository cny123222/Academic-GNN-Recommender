# ACM Report TODO

This document lists the experiments and figures still needed to turn the current report draft into a stronger ACM-style paper.

## Experiment Entry Point / 统一实验入口

`tools/run_experiments.py` is a single entry point that reproduces the held-out
(per-author disjoint train/select/test) evaluation and lets you switch each
**signal pathway** on/off, so most experiments below can be run without retraining.
It reuses the already-dumped held-out scores plus cheap recomputed structural/
similarity signals, then re-fuses any subset and reports held-out Macro-F1.

`tools/run_experiments.py` 是一个统一入口：复现按作者切分的 held-out 评测，并把每条
信号通路做成独立开关，因此下面大部分实验无需重训模型即可跑。它复用已落盘的 held-out
分数，加上现算的结构/相似度信号，对任意信号子集重新融合并报告 held-out Macro-F1。

Signal pathways / 信号通路: `base`, `pool`, `n2v_mean`, `n2v_max`, `content_mean`,
`content_max`, `overlap`, `coauthor`, `cociteauthor`, `nc`, `is_cold`.
Fusion modes / 融合方式: `linear` (linear anchor), `gbdt` (meta-stacker), `blend`.

```bash
python tools/run_experiments.py --list-signals          # 查看所有信号通路
python tools/run_experiments.py --exp e1                # E1 ablation
python tools/run_experiments.py --exp all --out outputs/experiments/run.md
python tools/run_experiments.py --exp custom --disable pool n2v_max --fusion linear
python tools/run_experiments.py --exp custom --only base pool n2v_max
```

Coverage / 覆盖: this script directly computes E1, E2, E3, E4, E6, E8 below.
E5 (feature-fusion inside the encoder) still needs encoder retraining via
`tools/eval_cnsgnn.py`; E7 and E9 are cross-submission meta-analyses done manually.
该脚本可直接计算下面的 E1、E2、E3、E4、E6、E8；E5 仍需用 `tools/eval_cnsgnn.py`
重训编码器；E7、E9 是跨提交版本的人工汇总分析。

## Experiments To Add / 待补实验

E1. Full ablation table / 完整消融实验表  
Isolate the marginal contribution of the structural baseline, pair-centric GNN base, node2vec MAX axis, self-supervised pool, linear anchor, and GBDT stacker.  
分别验证结构 baseline、pair-centric GNN base、node2vec MAX 轴、自监督 pool、linear anchor 和 GBDT stacker 的边际贡献。

E2. Connector-regime analysis / Connector 分区表现分析  
Report results by citation-overlap count, coauthor connector count, co-citing-author connector count, total connector count, and zero-connectivity cases.  
按照 citation overlap 数量、coauthor connector 数量、co-citing-author connector 数量、总连接数以及零连接样本分别报告结果。

E3. Cold/warm split / 冷启动与非冷启动划分实验  
Evaluate separately for authors with few references, authors with many references, sparse candidate pairs, and dense candidate pairs.  
分别评估引用很少的作者、引用较多的作者、稀疏候选 pair 和密集候选 pair 上的表现。

E4. Self-supervised member contribution / 自监督成员贡献分析  
Measure the standalone and ensemble performance of the dropout, cross-view, and meta-network variants.  
分别测试 dropout、cross-view 和 meta-network 三个自监督成员的单独效果以及 ensemble 后的增益。

E5. Feature-fusion ablation / 特征融合消融实验  
Compare paper content only, node2vec only, and content plus node2vec feature fusion inside the pair-centric encoder.  
比较只用论文内容特征、只用 node2vec 特征、以及内容特征加 node2vec 融合特征时 pair-centric encoder 的效果。

E6. GBDT interpretability / GBDT 可解释性分析  
Add feature importance, partial dependence, or grouped gain analysis to support the claim of connectivity-aware gating.  
补充 feature importance、partial dependence 或 grouped gain 分析，用来支撑 connectivity-aware gating 的论断。

E7. Validation alignment / 本地验证与 leaderboard 对齐分析  
Quantify how well the local ruler predicts public leaderboard movement across the main submissions.  
量化 local ruler 对主要提交版本在 public leaderboard 上涨跌方向和幅度的预测能力。

E8. Threshold sensitivity / 阈值敏感性实验  
Show Macro-F1 sensitivity around the selected operating point and report whether the best threshold is stable across validation splits.  
展示 Macro-F1 在最终阈值附近的敏感性，并报告最优阈值在不同 validation split 上是否稳定。

E9. Failed-model evidence / 无增益模型证据整理  
Summarize why LightGCN-style variants and extra hand-crafted axes did not add value after fusion.  
总结 LightGCN 类模型和额外手工特征轴在融合后没有带来增益的原因和证据。

## Figures To Add Or Redraw / 待补或重画图片

- Final system overview: redraw the current system diagram in a cleaner academic style with the four score paths and the final meta-stacker.
- Pair-centric CNS-GNN schematic: show one target author--paper pair, the three connector channels, query-conditioned attention, and decoder.
- Connector selection diagram: illustrate citation, coauthor, and co-citing-author connector construction and ranking criteria.
- Self-supervised view diagram: show dropout, schema-vs-metapath, and meta-network views as training-only augmentations.
- Connectivity-aware GBDT gating figure: visualize how the stacker changes reliance on GNN, embedding, and content signals across connectivity regimes.
- Ablation gain chart: plot incremental Macro-F1 improvements from the main stages.
- Validation alignment plot: scatter local-ruler deltas against public leaderboard deltas.

## Text To Polish Later

- Replace temporary figure captions once the diagrams are redrawn.
- Add a fuller experimental protocol section if more local-validation details become available.
- Tighten the appendix after the final ablation table is available.
- Check all references for venue, page, and DOI completeness before final submission.

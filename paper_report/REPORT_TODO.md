# ACM Report TODO

This document lists the experiments and figures still needed to turn the current report draft into a stronger ACM-style paper.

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

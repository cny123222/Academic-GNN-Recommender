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
python tools/run_experiments.py --exp e1                # signal ablation
python tools/run_experiments.py --exp all --out outputs/experiments/run.md
python tools/run_experiments.py --exp custom --disable pool n2v_max --fusion linear
python tools/run_experiments.py --exp custom --only base pool n2v_max
# sensitivity knobs / 敏感度旋钮:
python tools/run_experiments.py --exp custom --fusion blend --blend-w 0.6
python tools/run_experiments.py --exp custom --only base pool n2v_max --fusion linear --lin-w 0.6 0.1 0.3
python tools/run_experiments.py --exp custom --fusion gbdt --gbdt-lr 0.1 --gbdt-leaves 63 --gbdt-iter 600 --gbdt-l2 5
# NOTE: --seed N (N!=0) needs re-dumped base/pool (logs/*_s<N>.npz); otherwise it errors out.
```

Coverage / 覆盖: this script directly computes the Main table (M1-M4), ablations
A1/A2/A3, analyses B1/B2/B3, and sensitivities S1/S2/S3/S4/S5 (see the plan below).
M0 comes from `tools/eval_fusion_holdout.py`; A4 (E5, feature-fusion in the encoder)
needs retraining via `tools/eval_cnsgnn.py`; C1/C2 (E7/E9) are manual cross-submission analyses.
该脚本可直接计算主表 M1-M4、消融 A1/A2/A3、分析 B1/B2/B3 和敏感度 S1-S5（见下方计划）；
M0 由 `tools/eval_fusion_holdout.py` 给出；A4（E5，编码器内特征融合）需用
`tools/eval_cnsgnn.py` 重训；C1/C2（E7/E9）为人工跨提交分析。

## Experiment Plan / 实验计划

Status / 状态: none of the experiments below have been run for real yet (only quick
smoke checks). Run them in the order Main -> Ablation -> Analysis -> Sensitivity.
下面的实验都还没有正式跑过（只做过冒烟测试）。建议按 主实验 -> 消融 -> 分析 -> 敏感度 的顺序进行。

### 0. Common protocol / 通用实验协议

These settings are shared by every experiment unless stated otherwise.
以下设置为所有实验默认共享，除非单独说明。

- Split / 数据划分: per-author disjoint train/select/test = 80% / 10% / 10%
  (`three_way_split`, split seed 0); authors with < 3 positives stay in train only.
  按作者把正样本划成 train/select/test = 80/10/10，少于 3 个正样本的作者只进 train。
- Negatives / 负样本: `NegativeSampler` random, seed 0; select/test are balanced
  (1 negative per positive, pos_rate ~ 0.5); training uses neg-ratio 2.
  评测集每个正样本配 1 个随机负样本（正例率约 0.5），训练用 neg-ratio=2。
- Primary metric / 主指标: **Macro-F1** (competition metric). Threshold chosen on
  `select` (best Macro-F1) and reported on `test`. Secondary: ROC-AUC and the
  best-threshold (oracle) Macro-F1 for upper-bound reference.
  主指标是 Macro-F1（比赛指标）：阈值在 select 上选、在 test 上报告；辅以 ROC-AUC 和
  test 上的 oracle 最优阈值 Macro-F1 作为上界参考。
- Leaderboard threshold / 排行榜阈值: fixed positive rate 0.4952 (`threshold_for_pos_rate`).
  正式提交用固定正例率 0.4952 定阈值。
- Reused held-out signals / 复用的 held-out 信号: base = 0.5 * (d13_pure_hold + cns_warm);
  pool = mean(crossview, meta, drop); similarity axes from `n2v_paper_emb.npy` and the
  USE content features; connectors recomputed on the train graph.

### 1. Main experiments / 主实验

**M-table. Progressive system build-up / 系统逐级搭建主表.**
Goal / 目标: show each stage's contribution to the final score.
Configurations compared / 对比配置 (held-out test Macro-F1):

| ID | Configuration / 配置 | Signals / 信号 | Fusion |
|----|----------------------|----------------|--------|
| M0 | Structural baseline (no GNN) / 纯结构 baseline | 0.2 jaccard + 0.4 metapath_ra + 0.4 metapath_cocite | weighted sum |
| M1 | CNS-GNN base only / 仅 GNN base | base | linear |
| M2 | + SSL pool / 加自监督池 | base, pool | linear |
| M3 | Linear anchor (+ n2v MAX) / 线性锚 | base, pool, n2v_max | linear |
| M4 | **Full meta-stack (final) / 最终元堆叠** | all 11 signals | blend (0.5 linear + 0.5 GBDT) |

Parameters / 参数: linear-anchor weights base:n2v_max:pool = 0.44:0.11:0.45
(i.e. 0.55*(0.8 base + 0.2 n2v_max) + 0.45 pool); blend weight 0.5; GBDT
learning_rate 0.05, max_leaf_nodes 31, max_iter 300, l2 1.0; base/pool each = 3-seed
ensemble (seeds 0,1,2).
Metric / 衡量: held-out test Macro-F1 (select-thr) + ROC-AUC; plus public-LB Macro-F1 where a submission exists.
Commands / 命令:

```bash
# M0 is printed by the structural-blend line of:
python tools/eval_fusion_holdout.py
python tools/run_experiments.py --exp custom --only base --fusion linear              # M1
python tools/run_experiments.py --exp custom --only base pool --fusion linear         # M2
python tools/run_experiments.py --exp custom --only base pool n2v_max --fusion linear # M3
python tools/run_experiments.py --exp custom --fusion blend --blend-w 0.5             # M4 (all signals)
```

### 1b. External baselines / 外部基线对比

**M-ext. Baseline models on the same held-out split / 同一划分上的基线模型.**
Goal / 目标: place the system against external models (TA starter and classic GNNs)
on the identical held-out split and eval pairs for a fair comparison.
Configurations / 配置:

| ID | Baseline / 基线 | Notes |
|----|-----------------|-------|
| B-TA | TA starter (`HeteroRecommender`) | `tools/eval_ta_baseline.py`; DONE: 3-seed macro-F1 0.8496 |
| B-LGCN | LightGCN (`src/models/lightgcn.py`) | `tools/eval_baselines.py --model lightgcn`; DONE: 3-seed macro-F1 0.7328 |
| B-HGNN | Heterogeneous GNN (`src/models/hgnn.py`) | `tools/eval_baselines.py --model hgnn`; DONE: 3-seed macro-F1 0.9007 |
| B-MAGNN | MAGNN (`src/models/magnn.py`) | available via `tools/eval_fusion_holdout.py` (fusion variant; pure MAGNN needs a wrapper) |

Parameters (TA) / 参数（TA）: author Embedding dim 512, hidden 64, out 10, Adam
lr 0.01, wd 1e-5, 60 epochs, batch 32768, margin loss `(1-pos+neg)_+`.
Metric / 衡量: full metric set on held-out test (same as the main table).
Command / 命令: `python tools/eval_ta_baseline.py --ens-seeds 0 1 2 --dump ta_baseline`
Result so far / 已得结果: TA single-seed macro-F1 ~0.82-0.83; 3-seed ensemble
macro-F1 0.8496 (F1 0.8538, AUC 0.9065) -- below the structural baseline M0 (0.867)
and far below the final system M4 (0.957). / TA 单 seed ~0.82-0.83，3-seed 集成 0.8496，
低于结构 baseline M0(0.867)，远低于最终系统 M4(0.957)。

### 2. Ablation experiments / 消融实验

**A1. Signal-pathway ablation / 信号通路消融 (E1).**
Configs / 对比: full set vs leave-one-out (remove one of the 11 signals) vs cumulative add.
Metric / 衡量: test best-thr Macro-F1 and delta vs full.
Command: `python tools/run_experiments.py --exp e1 --fusion blend --blend-w 0.5`

**A2. Fusion-mode ablation / 融合方式消融.**
Configs / 对比: linear anchor only / GBDT only / blend, all on the full signal set.
Metric / 衡量: test Macro-F1.
Commands:
```bash
python tools/run_experiments.py --exp custom --fusion linear
python tools/run_experiments.py --exp custom --fusion gbdt
python tools/run_experiments.py --exp custom --fusion blend --blend-w 0.5
```

**A3. Self-supervised member ablation / 自监督成员消融 (E4).**
Configs / 对比: dropout, cross-view, meta-network standalone vs their ensemble (= pool).
Metric / 衡量: test best-thr Macro-F1 + ROC-AUC.
Command: `python tools/run_experiments.py --exp e4`

**A4. Feature-fusion ablation / 特征融合消融 (E5, needs retraining).**
Configs / 对比 inside the pair-centric encoder: content-only vs content + node2vec
(node2vec-only requires a small code edit to drop the content branch).
Parameters / 参数: epochs 40, lr 2e-3, wd 1e-5, hidden 128, dropout 0.3, batch 16384,
neg-ratio 2, ens-seeds 0,1,2.
Metric / 衡量: held-out test Macro-F1.
Commands:
```bash
python tools/eval_cnsgnn.py --dump ff_content                                  # content only
python tools/eval_cnsgnn.py --n2v-emb outputs/scores/n2v_paper_emb.npy --dump ff_content_n2v  # content + n2v
```

### 3. Analysis experiments / 分析实验

**B1. Connector-regime breakdown / Connector 分区分析 (E2).**
Configs / 分组: bins {0, 1, 2-3, 4-7, 8+} for overlap / coauthor / cociteauthor / nc.
Metric / 衡量: within-bin Macro-F1 at the global threshold, plus bin size and pos_rate.
Command: `python tools/run_experiments.py --exp e2`

**B2. Cold/warm breakdown / 冷启动—活跃分析 (E3).**
Configs / 分组: author reference-degree bins {1-2, 3-5, 6-10, 11-25, 26+} and total-connectivity bins {0,1,2-3,4-7,8+}.
Metric / 衡量: within-bin Macro-F1 at the global threshold.
Command: `python tools/run_experiments.py --exp e3`

**B3. GBDT interpretability / GBDT 可解释性 (E6).**
Configs / 内容: permutation feature importance over the 11 signals (optionally add partial-dependence later).
Parameters / 参数: scoring ROC-AUC, n_repeats 5, GBDT as in the main table.
Metric / 衡量: mean +/- std AUC drop per signal (supports the connectivity-aware gating claim).
Command: `python tools/run_experiments.py --exp e6`

### 4. Sensitivity experiments / 敏感度实验

**S1. Threshold sensitivity / 阈值敏感性 (E8).**
Configs / 对比: best threshold +/- {0.01, 0.02, 0.05, 0.10}; also report whether the
select-chosen threshold matches the test-optimal one, and its stability across split seeds.
Metric / 衡量: test Macro-F1 vs threshold offset.
Commands:
```bash
python tools/run_experiments.py --exp e8
for s in 0 1 2 3 4; do python tools/run_experiments.py --exp e8 --seed $s; done   # 阈值跨 split 稳定性
```

**S2. Blend-weight sensitivity / 融合权重敏感性.**
Configs / 对比: blend weight in {0.0, 0.3, 0.5, 0.55, 0.6, 0.65, 0.7, 1.0} (0 = pure linear, 1 = pure GBDT).
Metric / 衡量: test Macro-F1.
Command: `for w in 0.0 0.3 0.5 0.55 0.6 0.65 0.7 1.0; do python tools/run_experiments.py --exp custom --fusion blend --blend-w $w; done`

**S3. Linear-anchor weight sensitivity / 线性锚权重敏感性.**
Configs / 对比: vary base:n2v_max:pool weights, e.g. {0.44:0.11:0.45 (default), 0.6:0.1:0.3, 0.5:0.0:0.5, 0.33:0.33:0.33}.
Metric / 衡量: test Macro-F1.
Command: `python tools/run_experiments.py --exp custom --only base pool n2v_max --fusion linear --lin-w 0.6 0.1 0.3`

**S4. GBDT hyperparameter sensitivity / GBDT 超参敏感性.**
Configs / 对比: learning_rate {0.03, 0.05, 0.1}, max_leaf_nodes {15, 31, 63}, max_iter {150, 300, 600}, l2 {0, 1, 5} (one-at-a-time).
Metric / 衡量: test Macro-F1.
Command: `python tools/run_experiments.py --exp custom --fusion gbdt --gbdt-lr 0.1 --gbdt-leaves 63 --gbdt-iter 600 --gbdt-l2 5`

**S5. Seed / split-seed stability / 随机种子与划分稳定性.**
Configs / 对比: (a) ensemble size for base/pool {1,3,5,7} (needs eval_cnsgnn re-dumps with `--ens-seeds`);
(b) rerun the full blend over split seeds {0,1,2,3,4}.
Important / 注意: the held-out base/pool dumps are tied to split seed 0. A real
multi-seed sweep must FIRST re-dump base/pool for each seed via `tools/eval_cnsgnn.py
--split-seed <s> --dump ..._s<s>` and `tools/eval_fusion_holdout.py --split-seed <s>`;
reusing the seed-0 dumps for another seed silently misaligns labels (now guarded with an error).
held-out 的 base/pool dump 与 split seed 0 绑定；真正的多 seed 扫描必须先用上面两个脚本
按各 seed 重新 dump，直接复用 seed-0 的 dump 会导致标签错位（现已加报错保护）。
Metric / 衡量: test Macro-F1 mean +/- std.
Command (after re-dumping per seed): `for s in 0 1 2 3 4; do python tools/run_experiments.py --exp custom --fusion blend --blend-w 0.5 --seed $s; done`

### 5. Supporting analyses / 支撑性分析

**C1. Validation alignment / 本地验证与排行榜对齐 (E7).**
Quantify how well the local held-out ruler predicts public-LB movement across the main
submissions (direction + magnitude). Cross-submission, done manually from the logs.
量化 local ruler 对主要提交版本在 public LB 上涨跌方向和幅度的预测能力（人工汇总）。

**C2. Failed-model evidence / 无增益模型证据 (E9).**
Summarize why LightGCN-style variants and extra hand-crafted axes did not add value after
fusion (use the existing `logs/*` runs as evidence). Cross-submission, manual.
总结 LightGCN 类模型与额外手工特征轴在融合后没有增益的原因和证据（人工汇总）。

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

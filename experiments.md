# Experiment Log

Each row is one run. Fill in `public_score` after submitting to Kaggle.

| time | model | config | val_f1 | val_roc_auc | val_pr_auc | threshold | frac_pred_pos | public_score | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-06-04 17:36 | baseline:popularity | seed=0 | 0.7318 | 0.7810 | 0.7757 | 1.7918 | 0.5899 |  | baseline |
| 2026-06-04 17:36 | baseline:feature_sim | seed=0 | 0.7022 | 0.7249 | 0.7209 | 0.6159 | 0.5138 |  | baseline |
| 2026-06-04 17:37 | baseline:graph_heuristic | seed=0 | 0.7375 | 0.8017 | 0.8025 | 2.0000 | 0.3545 |  | baseline |
| 2026-06-04 17:52 | hgnn | L2_h64_o64_bce_e98 | 0.7935 | 0.8328 | 0.7957 | 0.4215 | 0.5086 |  | best_epoch=98 |
| 2026-06-04 17:55 | lightgcn | d64_L3_e65 | 0.7187 | 0.7193 | 0.7187 | 0.5000 | 0.7195 |  | best_epoch=65 |
| 2026-06-04 18:03 | ensemble | hgnn:0.20+graph_heuristic:0.30+feature_sim:0.10+popularity:0.30+lightgcn:0.10 | 0.8007 | 0.8548 | 0.8453 | 0.2614 | 0.4946 | 0.89619 | first Kaggle submission (val harder than test) |
| 2026-06-04 18:14 | ensemble | hgnn:0.20+graph_heuristic:0.40+feature_sim:0.10+popularity:0.30 | 0.8006 | 0.8555 | 0.8467 | 0.2446 | 0.4950 |  | weighted score fusion |
| 2026-06-04 21:11 | baseline:popularity | seed=0_tune=accuracy | 0.7127 | 0.7810 | 0.7757 | 2.3979 | 0.4446 |  | baseline |
| 2026-06-04 21:11 | hgnn | L3_h128_o128_bce_e2_tune=accuracy | 0.6916 | 0.6480 | 0.5806 | 0.5136 | 0.6171 |  | best_epoch=2 |
| 2026-06-04 21:11 | baseline:feature_sim | seed=0_tune=accuracy | 0.6770 | 0.7249 | 0.7209 | 0.6721 | 0.3864 |  | baseline |
| 2026-06-04 21:12 | baseline:graph_heuristic | seed=0_tune=accuracy | 0.7375 | 0.8017 | 0.8025 | 2.0000 | 0.3545 |  | baseline |
| 2026-06-04 21:20 | hgnn | L3_h128_o128_bce_e698_tune=roc_auc | 0.8230 | 0.8848 | 0.8762 | 0.6857 | 0.4396 |  | best_epoch=698 |
| 2026-06-04 21:21 | lightgcn | d64_L3_e58_tune=roc_auc | 0.7040 | 0.7196 | 0.7182 | 0.5000 | 0.5727 |  | best_epoch=58 |
| 2026-06-04 21:23 | ensemble | hgnn:0.40+graph_heuristic:0.20+feature_sim:0.10+popularity:0.30_tune=accuracy | 0.8266 | 0.8814 | 0.8773 | 0.4359 | 0.4411 |  | weighted score fusion |

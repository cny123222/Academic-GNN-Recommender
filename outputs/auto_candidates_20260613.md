# Auto-screen day 13 summary (2026-06-13/14)

Consolidated results from `run_day13_remainder.ps1`, `run_day13_aggressive.ps1`, `run_missing_evals.ps1`.

## Kaggle submission (best auto-screen)

| CSV | held-out mF1 | frac | public macro-F1 |
| --- | --- | --- | --- |
| **auto_d13_aggressive_pool.csv** | 0.9493 (combine) | 0.4950 | **0.95627** |

Recipe: 7-seed logit builds for heads8, nr3, pure, v20 → `blend_submission.py --frac-pos 0.495`.

## Solo eval ranking (3-seed)

| config | mF1 | CSV |
| --- | --- | --- |
| ag_lt_heads8 | 0.9491 | auto_ag_lt_heads8.csv |
| cv_learntemp | 0.9488 | auto_cv_learntemp.csv |
| ag_lt_nr3 / w07 | 0.9487 | auto_ag_lt_nr3.csv |
| d13_v20 | 0.9486 | auto_d13_v20.csv |
| d13_pure | 0.9484 | auto_d13_pure.csv |

## Bug fixes (day13)

- PowerShell `Run-Eval($name, $args)` shadowed `$args` → overnight 0.9317 invalid
- `blend_submission.py` logit-scale cache → old pool CSV frac=1.0

Champion remains **v23 public 0.96209**.

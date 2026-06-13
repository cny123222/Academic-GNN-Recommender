# Auto-screen batch 1 — crossview variants (2026-06-12)

3-seed honest held-out eval (`eval_cnsgnn.py`, `--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2`).
7-seed logit submission (`predict_cnsgnn.py`, `--ens-seeds 0 1 2 3 4 5 6 --ens-agg logit`).

| config | TEST_mF1 | best agg | sharp [0.4,0.6] | test_auc | status |
| --- | --- | --- | --- | --- | --- |
| crossview + rel-fusion | 0.9482 | mean | 0.019 | 0.9879 | OK |
| crossview + learn-temp | **0.9488** | mean | 0.020 | 0.9881 | OK (best batch1) |
| crossview + heads 4 | 0.9482 | logit | 0.021 | 0.9881 | OK |

Reference: plain crossview ssl-w=0.5 (Day 8, 7-seed) held-out **0.9525**; 3-seed runs here are ~0.004 lower due to fewer seeds.

## Eval CLI (batch 1)

```powershell
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$common = "--coauthor --cociteauthor --ssl-mode crossview --batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"

# 1. rel-fusion
& $py -u tools/eval_cnsgnn.py $common --ssl-weight 0.5 --rel-fusion

# 2. learn-temp (best)
& $py -u tools/eval_cnsgnn.py $common --ssl-weight 0.5 --learn-temp

# 3. heads 4
& $py -u tools/eval_cnsgnn.py $common --ssl-weight 0.5 --heads 4
```

## Predict / Kaggle submission CLI (batch 1)

Output: `outputs/submissions/auto_cv_<name>.csv` (gitignored).

```powershell
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$sub = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"

& $py -u tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion $sub --name auto_cv_relfusion
& $py -u tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --learn-temp $sub --name auto_cv_learntemp
& $py -u tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --heads 4 $sub --name auto_cv_heads4
```

Submit (requires `~/.kaggle/kaggle.json`):

```powershell
python tools/kaggle_submit.py -c <competition> -f outputs/submissions/auto_cv_learntemp.csv -m "crossview learn-temp batch1"
```

Logs: `outputs/eval_cv_relfusion.log`, `outputs/eval_cv_learntemp.log`, `outputs/eval_cv_heads4.log`.

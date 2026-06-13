# Kaggle submission CSVs

Submission files are generated under `outputs/submissions/` (gitignored). Regenerate with:

```powershell
# All auto-screen configs + v20 champion reference (7-seed logit ensemble)
.\test_env\run_predict_submissions.ps1
```

Or individually:

```powershell
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$common = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"

# v20 champion (dropout SSL, public 0.96151)
& $py -u tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 $common --name v20_champion

# Best crossview auto-screen candidate (see auto_candidates_20260612.md for held-out scores)
& $py -u tools/predict_cnsgnn.py --coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion $common --name auto_cv_relfusion
```

Submit to Kaggle:

```powershell
python tools/kaggle_submit.py -c <competition-slug> -f outputs/submissions/auto_cv_relfusion.csv -m "crossview rel-fusion auto-screen"
```

Requires `~/.kaggle/kaggle.json` credentials (never commit).

# Kaggle submission CSVs

Submission files are generated under `outputs/submissions/` (gitignored). Regenerate with:

```powershell
# Day13 pipeline (remainder + aggressive + missing eval)
.\test_env\run_day13_remainder.ps1   # chains aggressive + blends

# Or legacy batch1/2 scripts
.\test_env\run_predict_submissions.ps1
```

## Best auto-screen submission (2026-06-14)

| CSV | held-out | public | frac |
| --- | --- | --- | --- |
| **auto_d13_aggressive_pool.csv** | 0.9493 | **0.95627** | 0.4950 |

```powershell
python tools/kaggle_submit.py -c cs-3319-02-project-2-recommendation-systems-2026-spring `
  -f outputs/submissions/auto_d13_aggressive_pool.csv -m "d13 aggressive pool"
```

Overall champion: **v23 @ 0.96209** (`tools/build_v23_pool.py`).

Requires `~/.kaggle/access_token` or `kaggle.json` (never commit).

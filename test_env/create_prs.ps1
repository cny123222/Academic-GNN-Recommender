# Create single consolidated PR (run after: gh auth login)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

gh auth status

$head = "feat/crossview-auto-screen-2026-06-13"
$existing = gh pr list --head $head --json url --jq ".[0].url" 2>$null
if ($existing -and $existing -ne "null") {
    Write-Host "PR exists: $existing"
    exit 0
}

$body = @"
## Summary
Crossview auto-screen campaign (2026-06-12–14): batch1/2/overnight/day13 aggressive sweep, pipeline bug fixes, and **Kaggle submission auto_d13_aggressive_pool public 0.95627**.

- Fix PowerShell ``Run-Eval($name, `$args)`` bug (overnight 0.9317 invalid evals)
- Fix ``blend_submission.py`` logit-scale score caches (pool CSV frac=1.0)
- Day13 scripts: ``run_day13*.ps1``, ``run_missing_evals.ps1`` (serial GPU pipeline)
- **Best auto-screen public: 0.95627** (aggressive pool); held-out pool 0.9493
- Overall champion remains **v23 @ 0.96209**

## Key results
| submission | held-out mF1 | public |
| auto_d13_aggressive_pool | 0.9493 | **0.95627** |
| ag_lt_heads8 solo | 0.9491 | — |
| cv_learntemp | 0.9488 | — |
| d13_pool2 (pure+v20) | 0.9486 | — |

## Test plan
- [ ] Review ``experiments.md`` Day13 sections + ``HANDOFF.md``
- [ ] Regenerate CSV: ``test_env/run_predict_submissions.ps1``
- [ ] Confirm ``blend_submission.py`` on logit caches
"@

$url = gh pr create --head $head --base main --title "Crossview auto-screen pipeline + aggressive pool (public 0.95627)" --body $body
Write-Host "CREATED: $url"

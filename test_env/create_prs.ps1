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
- Fix PowerShell ``Run-Eval($name, `$args)`` bug: channel flags never reached ``eval_cnsgnn.py`` (overnight 0.9317 invalid)
- Fix ``blend_submission.py`` logit-scale score cache handling (pool CSV frac=1.0 bug)
- Day13 pipeline: remainder evals + aggressive sweep + missing-eval ``combine_ens`` pool F1
- Best held-out: aggressive pool **0.9493**, solo heads8 **0.9491** (3-seed; below v23 0.9544)

## Key results (3-seed honest held-out macro-F1)
| config | mF1 |
| aggressive pool (heads8+nr3+pure+v20) | 0.9493 |
| ag_lt_heads8 | 0.9491 |
| cv_learntemp | 0.9488 |
| d13_pool2 (pure+v20) | 0.9486 |

## Scripts added
``test_env/run_day13*.ps1``, ``run_missing_evals.ps1`` — serial GPU pipeline

## Test plan
- [ ] Review ``experiments.md`` Day13 + aggressive sections
- [ ] Verify ``blend_submission.py`` on logit caches
- [ ] Kaggle: ``outputs/submissions/auto_d13_aggressive_pool.csv`` (frac=0.495)
"@

$url = gh pr create --head $head --base main --title "Add crossview predict support and auto-screen pipeline (batch1/2 + overnight)" --body $body
Write-Host "CREATED: $url"

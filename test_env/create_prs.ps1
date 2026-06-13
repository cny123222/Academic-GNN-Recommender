# Create single consolidated PR (run after: gh auth login)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

gh auth status

$head = "feat/crossview-auto-screen-2026-06-12"
$existing = gh pr list --head $head --json url --jq ".[0].url" 2>$null
if ($existing -and $existing -ne "null") {
    Write-Host "PR exists: $existing"
    exit 0
}

$body = @"
## Summary
- crossview SSL in ``predict_cnsgnn.py`` (already on main: dropout / crossview / meta)
- batch1: rel-fusion, learn-temp, heads4 eval + submission recipes
- batch2: sslw0.3, relfusion+learntemp
- overnight: 6 new configs, parameter analysis, ``test_env`` scripts
- ``tools/blend_submission.py`` for logit score pooling
- Kaggle CSV generation docs in ``submissions/README.md``

## Test plan
- [ ] Review ``experiments.md`` auto-screen rows
- [ ] Regenerate CSV via ``test_env/run_predict_submissions.ps1``
"@

$url = gh pr create --head $head --base main --title "Add crossview predict support and auto-screen pipeline (batch1/2 + overnight)" --body $body
Write-Host "CREATED: $url"

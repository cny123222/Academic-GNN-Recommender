# Generate batch1 Kaggle CSVs (run sequentially on GPU).
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$sub = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"
$configs = @(
    @{ name = "auto_cv_relfusion"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion" },
    @{ name = "auto_cv_learntemp"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --learn-temp" },
    @{ name = "auto_cv_heads4"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --heads 4" }
)
foreach ($c in $configs) {
    $csv = "outputs/submissions/$($c.name).csv"
    if (Test-Path $csv) { Write-Host "SKIP $($c.name) (exists)"; continue }
    Write-Host "=== predict $($c.name) ==="
    $argList = ($c.args + " " + $sub + " --name " + $c.name).Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/predict_cnsgnn.py @argList
    Write-Host "=== done $($c.name) exit=$LASTEXITCODE ==="
}
Write-Host "BATCH1_PREDICT_DONE"

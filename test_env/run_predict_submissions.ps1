# Generate Kaggle submission CSVs for auto-screen configs (7-seed logit ensemble).
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not (Test-Path outputs/submissions)) { New-Item -ItemType Directory -Path outputs/submissions -Force | Out-Null }

$common = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"
$configs = @(
    @{ name = "auto_cv_relfusion"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion" },
    @{ name = "auto_cv_learntemp"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --learn-temp" },
    @{ name = "auto_cv_heads4"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --heads 4" },
    @{ name = "auto_cv_sslw03"; args = "--coauthor --cociteauthor --ssl-weight 0.3 --ssl-mode crossview" },
    @{ name = "auto_cv_relfusion_learntemp"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion --learn-temp" },
    @{ name = "v20_champion"; args = "--coauthor --cociteauthor --ssl-weight 0.5" }
)

foreach ($c in $configs) {
    Write-Host "=== predict $($c.name) ==="
    $argList = ($c.args + " " + $common + " --name " + $c.name).Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/predict_cnsgnn.py @argList
}

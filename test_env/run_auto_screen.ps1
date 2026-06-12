# Auto-screen 5 crossview configs (3-seed held-out eval on 8GB GPU).
# Usage: .\test_env\run_auto_screen.ps1
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not (Test-Path outputs)) { New-Item -ItemType Directory -Path outputs | Out-Null }

$configs = @(
    @{ name = "cv_relfusion"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion" },
    @{ name = "cv_learntemp"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --learn-temp" },
    @{ name = "cv_heads4"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --heads 4" },
    @{ name = "cv_sslw03"; args = "--coauthor --cociteauthor --ssl-weight 0.3 --ssl-mode crossview" },
    @{ name = "cv_relfusion_learntemp"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion --learn-temp" }
)
$common = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"

foreach ($c in $configs) {
    $log = "outputs/eval_$($c.name).log"
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "ENSEMBLE\(3\)" -Quiet)) {
        Write-Host "SKIP $($c.name) (already done)"
        continue
    }
    Write-Host "=== START $($c.name) ==="
    "NOTE: 3-seed eval for speed on 8GB GPU; 7-seed may score higher on held-out." | Set-Content -Path $log -Encoding utf8
    $argList = ($c.args + " " + $common).Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    Write-Host "=== DONE $($c.name) exit=$LASTEXITCODE ==="
}

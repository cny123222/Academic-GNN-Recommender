# Batch 2 auto-screen: cv_sslw03 + cv_relfusion_learntemp (runs after batch1 PR).
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not (Test-Path outputs)) { New-Item -ItemType Directory -Path outputs | Out-Null }

$common = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"
$configs = @(
    @{ name = "cv_sslw03"; args = "--coauthor --cociteauthor --ssl-weight 0.3 --ssl-mode crossview" },
    @{ name = "cv_relfusion_learntemp"; args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion --learn-temp" }
)

foreach ($c in $configs) {
    $log = "outputs/eval_$($c.name).log"
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "ENSEMBLE\(3\)" -Quiet)) {
        Write-Host "SKIP $($c.name) (already complete)"
        continue
    }
    Write-Host "=== START $($c.name) ==="
    "NOTE: 3-seed eval; 7-seed may score higher on held-out." | Set-Content -Path $log -Encoding utf8
    $argList = ($c.args + " " + $common).Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    Write-Host "=== DONE $($c.name) exit=$LASTEXITCODE ==="
}
Write-Host "BATCH2_EVAL_DONE"

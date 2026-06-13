# Wait for cv_sslw03 eval to finish, then run cv_relfusion_learntemp (batch 2).
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$log3 = "outputs/eval_cv_sslw03.log"
Write-Host "Waiting for cv_sslw03..."
while ($true) {
    if ((Test-Path $log3) -and (Select-String -Path $log3 -Pattern "ENSEMBLE\(3\)" -Quiet)) { break }
    Start-Sleep -Seconds 60
}
Write-Host "cv_sslw03 complete; starting cv_relfusion_learntemp"
$log5 = "outputs/eval_cv_relfusion_learntemp.log"
if ((Test-Path $log5) -and (Select-String -Path $log5 -Pattern "ENSEMBLE\(3\)" -Quiet)) {
    Write-Host "SKIP cv_relfusion_learntemp (already complete)"
} else {
    $args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion --learn-temp --batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"
    "NOTE: 3-seed eval batch2." | Set-Content -Path $log5 -Encoding utf8
    $argList = $args.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log5 -Encoding utf8
}
Write-Host "BATCH2_BACKGROUND_DONE"

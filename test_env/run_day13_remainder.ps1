# Serial remainder: 5 evals + 7-seed predicts + blend (GPU one-at-a-time).
$ErrorActionPreference = "Continue"
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = "D:\projects\Academic-GNN-Recommender"
Set-Location $root
$plog = "outputs/pipeline_20260613.log"
$evalBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"
$predBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"
$baseCv = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.5"

function Log($m) { $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"; "$ts $m" | Tee-Object -FilePath $plog -Append }

function Wait-Gpu {
    while ($true) {
        $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -EA SilentlyContinue |
            Where-Object { $_.CommandLine -match "eval_cnsgnn|predict_cnsgnn" }
        if (-not $p) { break }
        Log "GPU busy ($($p.Count) job); wait 60s"
        Start-Sleep 60
    }
}

function Run-Eval($name, $configArgs) {
    $log = "outputs/eval_$name.log"
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "coauthor precompute" -Quiet) -and (Select-String -Path $log -Pattern "ENSEMBLE\(3\)" -Quiet)) {
        Log "SKIP eval $name (valid)"
        return
    }
    Wait-Gpu
    Log "START eval $name"
    "NOTE: day13 serial $(Get-Date -Format u)" | Set-Content $log -Encoding utf8
    $argList = ($configArgs + " " + $evalBs).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Log "RETRY eval $name batch=1024"
        $argList = ($configArgs + " --batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2").Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
        & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    }
    Log "DONE eval $name exit=$LASTEXITCODE"
}

function Run-Predict($name, $configArgs) {
    Wait-Gpu
    Log "START predict $name"
    Remove-Item "outputs/submissions/$name.csv", "outputs/scores/$name.npy" -Force -EA SilentlyContinue
    $argList = ($configArgs + " " + $predBs + " --name " + $name).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/predict_cnsgnn.py @argList 2>&1 | Tee-Object -FilePath $plog -Append
    Log "DONE predict $name exists=$(Test-Path outputs/submissions/$name.csv)"
}

Log "=== REMAINDER START ==="

Run-Predict "auto_d13_pure" $baseCv

$evals = @(
    @{ n = "d13_negseed100"; a = "$baseCv --neg-seed 100" },
    @{ n = "d13_conn_sim"; a = "$baseCv --conn-sim" },
    @{ n = "d13_sslw07"; a = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.7" },
    @{ n = "d13_ssltemp025"; a = "$baseCv --ssl-temp 0.25" },
    @{ n = "d13_sslw04"; a = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.4" }
)
foreach ($c in $evals) { Run-Eval $c.n $c.a }

Run-Predict "auto_d13_v20" "--coauthor --cociteauthor --ssl-weight 0.5"

if ((Test-Path outputs/scores/auto_d13_pure.npy) -and (Test-Path outputs/scores/auto_d13_v20.npy)) {
    Wait-Gpu
    Log "blend pool2"
    & $py -u tools/blend_submission.py --names auto_d13_pure auto_d13_v20 --out auto_d13_pool2 --frac-pos 0.495 2>&1 | Tee-Object -FilePath $plog -Append
    & $py -u tools/blend_submission.py --names auto_d13_v20 auto_d13_pure --out auto_d13_v20_xview --frac-pos 0.495 2>&1 | Tee-Object -FilePath $plog -Append
}

Log "=== REMAINDER DONE ==="

# Chain aggressive sweep (waits for GPU if remainder jobs still finishing)
Log "=== CHAIN AGGRESSIVE ==="
& "$root\test_env\run_day13_aggressive.ps1"

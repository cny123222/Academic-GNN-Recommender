# Full pipeline: finish CSV generation, smoke tests, batch2 docs (2026-06-12).
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = "D:\projects\Academic-GNN-Recommender"
Set-Location $root
$plog = "outputs/pipeline_20260612.log"
$sub = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"
$evalCommon = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"
$expectedRows = 2047262

function Log($m) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$ts $m" | Tee-Object -FilePath $plog -Append
}

function Wait-GpuIdle {
    while ($true) {
        $n = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match "eval_cnsgnn|predict_cnsgnn" }).Count
        if ($n -eq 0) { break }
        Log "GPU busy: $n job(s)"
        Start-Sleep -Seconds 45
    }
}

function Run-Predict($name, $args) {
    $csv = "outputs/submissions/$name.csv"
    if (Test-Path $csv) {
        $sz = (Get-Item $csv).Length
        Log "SKIP predict $name (exists ${sz}B)"
        return
    }
    Log "START predict $name"
    $argList = ($args + " " + $sub + " --name " + $name).Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/predict_cnsgnn.py @argList 2>&1 | Tee-Object -FilePath $plog -Append
    if (Test-Path $csv) { Log "DONE predict $name size=$((Get-Item $csv).Length)" } else { Log "FAIL predict $name (no csv)" }
}

function Test-Csv($path) {
    if (-not (Test-Path $path)) { Log "TEST FAIL missing $path"; return $false }
    $lines = (Get-Content $path | Measure-Object -Line).Lines
    $dataRows = $lines - 1
    $pos = (Import-Csv $path | Where-Object { $_.label -eq "1" } | Measure-Object).Count
    $frac = if ($dataRows -gt 0) { [math]::Round($pos / $dataRows, 4) } else { 0 }
    $sz = (Get-Item $path).Length
    $ok = ($dataRows -eq $expectedRows) -and ($frac -ge 0.46) -and ($frac -le 0.52) -and ($sz -gt 15MB)
    Log "TEST $([IO.Path]::GetFileName($path)): rows=$dataRows frac_pos=$frac size=$sz => $(if($ok){'PASS'}else{'WARN'})"
    return $ok
}

Log "========== PIPELINE START =========="

# --- Phase 1: generation ---
Wait-GpuIdle

Run-Predict "auto_cv_learntemp" "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --learn-temp"
Run-Predict "auto_cv_heads4" "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --heads 4"

# batch2 eval: sslw03 done; retry config5 if no ENSEMBLE(3)
$log5 = "outputs/eval_cv_relfusion_learntemp.log"
if (-not (Select-String -Path $log5 -Pattern "ENSEMBLE\(3\)" -Quiet -ErrorAction SilentlyContinue)) {
    Log "START eval cv_relfusion_learntemp"
    "NOTE: 3-seed eval batch2 retry." | Set-Content -Path $log5 -Encoding utf8
    $args = "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion --learn-temp"
    $argList = ($args + " " + $evalCommon).Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log5 -Encoding utf8
    Log "DONE eval cv_relfusion_learntemp exit=$LASTEXITCODE"
} else { Log "SKIP eval cv_relfusion_learntemp (complete)" }

Run-Predict "auto_cv_sslw03" "--coauthor --cociteauthor --ssl-weight 0.3 --ssl-mode crossview"
Run-Predict "auto_cv_relfusion_learntemp" "--coauthor --cociteauthor --ssl-weight 0.5 --ssl-mode crossview --rel-fusion --learn-temp"

# --- Phase 2: smoke tests ---
Log "========== SMOKE TESTS =========="
foreach ($f in Get-ChildItem "outputs/submissions/auto_cv_*.csv" -ErrorAction SilentlyContinue) {
    Test-Csv $f.FullName | Out-Null
}

Log "========== PIPELINE GENERATION DONE =========="

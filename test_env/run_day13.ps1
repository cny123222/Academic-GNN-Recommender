# Day 13 auto-screen: 6 fresh 3-seed evals, top 7-seed predicts, blend fix validation.
$ErrorActionPreference = "Continue"
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = "D:\projects\Academic-GNN-Recommender"
Set-Location $root
$plog = "outputs/pipeline_20260613.log"
$evalBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"
$predBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"
$baseCv = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.5"
$expectedRows = 2047262

function Log($m) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$ts $m" | Tee-Object -FilePath $plog -Append
}

function Parse-EvalLog($logPath) {
    if (-not (Test-Path $logPath)) { return $null }
    $c = Get-Content $logPath -Encoding utf8 -Raw -EA SilentlyContinue
    if ($c -notmatch "ENSEMBLE\(3\)") { return $null }
    $agg = "mean"; $mf1 = "?"
    if ($c -match "BEST agg=(\w+) select-tuned_mF1=([\d.]+)") { $agg = $Matches[1]; $mf1 = $Matches[2] }
    $sharp = "?"
    if ($c -match "sharpness \(mean-agg\): frac in \[0\.4,0\.6\]=([\d.]+)") { $sharp = $Matches[1] }
    return @{ mf1 = [double]$mf1; agg = $agg; sharp = [double]$sharp }
}

function Run-Eval($name, $configArgs) {
    $log = "outputs/eval_$name.log"
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "coauthor precompute" -Quiet) -and (Select-String -Path $log -Pattern "ENSEMBLE\(3\)" -Quiet)) {
        Log "SKIP eval $name (valid result exists)"
        return Parse-EvalLog $log
    }
    Log "START eval $name"
    "NOTE: day13 3-seed eval $(Get-Date -Format u)" | Set-Content -Path $log -Encoding utf8
    $argList = ($configArgs + " " + $evalBs).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Log "RETRY eval $name batch=1024"
        $argList = ($configArgs + " --batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2").Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
        & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    }
    Log "DONE eval $name exit=$LASTEXITCODE"
    return Parse-EvalLog $log
}

function Run-Predict($name, $configArgs, [switch]$Force) {
    $csv = "outputs/submissions/$name.csv"
    $npy = "outputs/scores/$name.npy"
    if ((Test-Path $csv) -and (Test-Path $npy) -and -not $Force) {
        Log "SKIP predict $name (exists)"
        return
    }
    if ($Force) {
        Remove-Item $csv, $npy -Force -EA SilentlyContinue
    }
    Log "START predict $name"
    $argList = ($configArgs + " " + $predBs + " --name " + $name).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/predict_cnsgnn.py @argList 2>&1 | Tee-Object -FilePath $plog -Append
    if (-not (Test-Path $csv)) {
        Log "RETRY predict $name batch=1024"
        $argList = ($configArgs + " --batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit --name " + $name).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
        & $py -u tools/predict_cnsgnn.py @argList 2>&1 | Tee-Object -FilePath $plog -Append
    }
    Log "DONE predict $name exists=$(Test-Path $csv)"
}

function Test-Csv($path) {
    if (-not (Test-Path $path)) { Log "VALIDATE MISSING $path"; return }
    $lines = (Get-Content $path | Measure-Object -Line).Lines - 1
    $pos = (Import-Csv $path | Where-Object { $_.Predicted -eq "1" } | Measure-Object).Count
    $frac = if ($lines -gt 0) { [math]::Round($pos / $lines, 4) } else { 0 }
    $ok = ($lines -eq $expectedRows) -and ($frac -ge 0.46) -and ($frac -le 0.52)
    Log "VALIDATE $([IO.Path]::GetFileName($path)): rows=$lines frac=$frac $(if($ok){'PASS'}else{'WARN'})"
}

Log "========== DAY13 START $(Get-Date -Format u) =========="

# 6 untried / revalidate configs (overnight 0.9317 runs discarded)
$evals = @(
    @{ n = "d13_pure"; a = $baseCv },
    @{ n = "d13_negseed100"; a = "$baseCv --neg-seed 100" },
    @{ n = "d13_conn_sim"; a = "$baseCv --conn-sim" },
    @{ n = "d13_sslw07"; a = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.7" },
    @{ n = "d13_ssltemp025"; a = "$baseCv --ssl-temp 0.25" },
    @{ n = "d13_sslw04"; a = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.4" }
)
$results = @()
foreach ($c in $evals) {
    $r = Run-Eval $c.n $c.a
    if ($r) { $results += [PSCustomObject]@{ name = $c.n; mf1 = $r.mf1; sharp = $r.sharp; agg = $r.agg } }
}

# Sort by mF1, sharp <= 0.025 preferred
$top = $results | Sort-Object { if ($_.sharp -gt 0.025) { $_.mf1 - 0.01 } else { $_.mf1 } } -Descending | Select-Object -First 3
Log "TOP eval: $(($top | ForEach-Object { "$($_.name)=$($_.mf1)" }) -join ', ')"

# 7-seed predict for top 3 + mandatory pure crossview + v20 for blend
$predictMap = @{
    "auto_d13_pure" = $baseCv
    "auto_d13_v20" = "--coauthor --cociteauthor --ssl-weight 0.5"
}
foreach ($t in $top) {
    $pname = "auto_$($t.name)"
    $cfg = ($evals | Where-Object { $_.n -eq $t.name }).a
    if ($cfg -and $pname -ne "auto_d13_pure") { $predictMap[$pname] = $cfg }
}
foreach ($kv in $predictMap.GetEnumerator()) {
    Run-Predict $kv.Key $kv.Value -Force
}

# Regenerate blends with fixed blend_submission.py
if ((Test-Path "outputs/scores/auto_d13_pure.npy") -and (Test-Path "outputs/scores/auto_d13_v20.npy")) {
    Log "blend pool3 + v20_xview"
    & $py -u tools/blend_submission.py --names auto_d13_pure auto_d13_v20 --out auto_d13_pool2 --frac-pos 0.495 2>&1 | Tee-Object -FilePath $plog -Append
    & $py -u tools/blend_submission.py --names auto_d13_v20 auto_d13_pure --out auto_d13_v20_xview --frac-pos 0.495 2>&1 | Tee-Object -FilePath $plog -Append
}

Get-ChildItem "outputs/submissions/auto_d13_*.csv" -EA SilentlyContinue | ForEach-Object { Test-Csv $_.FullName }

# Write candidate summary
$table = ($results | ForEach-Object { "| $($_.name) | $($_.mf1) | $($_.sharp) | $($_.agg) |" }) -join "`n"
@(
"# Auto-screen day 13 (2026-06-13)",
"",
"| config | TEST_mF1 | sharp | best_agg |",
"| --- | --- | --- | --- |",
$table,
"",
"Predict: auto_d13_*.csv (7-seed logit, force-regenerated)."
) | Set-Content "outputs/auto_candidates_20260613.md" -Encoding utf8

Log "========== DAY13 DONE $(Get-Date -Format u) =========="

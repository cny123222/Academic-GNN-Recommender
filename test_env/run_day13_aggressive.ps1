# Aggressive day13 sweep: 6 high-risk configs targeting public >0.965.
# Waits for GPU, 3-seed eval -> 7-seed predict top-K + learn-temp regen + decorrelated pool.
$ErrorActionPreference = "Continue"
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = "D:\projects\Academic-GNN-Recommender"
Set-Location $root
$plog = "outputs/pipeline_20260613.log"
$evalBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"
$predBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"
$baseCv = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.5"
$learnTemp = "$baseCv --learn-temp"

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

function Parse-EvalLog($logPath) {
    if (-not (Test-Path $logPath)) { return $null }
    $c = [System.IO.File]::ReadAllText($logPath)
    if ($c -notmatch "ENSEMBLE\(3\)") { return $null }
    if ($c -notmatch "coauthor precompute") { return $null }
    $agg = "mean"; $mf1 = 0.0; $sharp = 0.03
    if ($c -match "BEST agg=(\w+) select-tuned_mF1=([\d.]+)") { $agg = $Matches[1]; $mf1 = [double]$Matches[2] }
    if ($c -match "sharpness \(mean-agg\): frac in \[0\.4,0\.6\]=([\d.]+)") { $sharp = [double]$Matches[1] }
    return @{ mf1 = $mf1; agg = $agg; sharp = $sharp }
}

function Run-Eval($name, $configArgs, [string]$evalBatch = $evalBs) {
    $log = "outputs/eval_$name.log"
    $prev = Parse-EvalLog $log
    if ($prev) {
        Log "SKIP eval $name (valid mF1=$($prev.mf1))"
        return $prev
    }
    Wait-Gpu
    Log "START eval $name [aggressive]"
    "NOTE: day13 aggressive $(Get-Date -Format u)" | Set-Content $log -Encoding utf8
    $argList = ($configArgs + " " + $evalBatch).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Log "RETRY eval $name batch=1024"
        $argList = ($configArgs + " --batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2").Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
        & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    }
    Log "DONE eval $name exit=$LASTEXITCODE"
    return Parse-EvalLog $log
}

function Run-Predict($name, $configArgs, [string]$predExtra = "") {
    Wait-Gpu
    Log "START predict $name [aggressive]"
    Remove-Item "outputs/submissions/$name.csv", "outputs/scores/$name.npy" -Force -EA SilentlyContinue
    $argList = ($configArgs + $predExtra + " " + $predBs + " --name " + $name).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/predict_cnsgnn.py @argList 2>&1 | Tee-Object -FilePath $plog -Append
    if (-not (Test-Path "outputs/submissions/$name.csv")) {
        Log "RETRY predict $name batch=1024"
        $argList = ($configArgs + $predExtra + " --batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit --name " + $name).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
        & $py -u tools/predict_cnsgnn.py @argList 2>&1 | Tee-Object -FilePath $plog -Append
    }
    Log "DONE predict $name exists=$(Test-Path outputs/submissions/$name.csv)"
}

Log "========== AGGRESSIVE START (target public >0.965) =========="

# 6 aggressive configs: stack best knobs + capacity + decorrelation + alt SSL
$agEvals = @(
    @{ n = "ag_lt_w07";    a = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.7 --learn-temp"; bs = $evalBs; note = "learn-temp + ssl-w0.7" },
    @{ n = "ag_lt_nr3";    a = "$learnTemp --neg-ratio 3"; bs = $evalBs; note = "learn-temp + neg-ratio 3" },
    @{ n = "ag_lt_nsbag";  a = "$learnTemp --neg-seed 100"; bs = $evalBs; note = "learn-temp + neg-seed 100" },
    @{ n = "ag_lt_h256";   a = "$learnTemp --hidden 256"; bs = "--batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2"; note = "learn-temp + hidden 256" },
    @{ n = "ag_lt_heads8"; a = "$learnTemp --heads 8"; bs = $evalBs; note = "learn-temp + 8-head MHA" },
    @{ n = "ag_meta_ssl";  a = "--coauthor --cociteauthor --ssl-mode meta --ssl-weight 0.5"; bs = $evalBs; note = "HGCL meta SSL" }
)

$results = @()
foreach ($c in $agEvals) {
    $r = Run-Eval $c.n $c.a $c.bs
    if ($r) {
        $score = if ($r.sharp -gt 0.025) { $r.mf1 - 0.005 } else { $r.mf1 }
        $results += [PSCustomObject]@{ name = $c.n; mf1 = $r.mf1; sharp = $r.sharp; score = $score; args = $c.a; note = $c.note }
    }
}

# Rank: penalize sharp > 0.025
$ranked = $results | Sort-Object score -Descending
Log "AGGRESSIVE eval ranking: $(($ranked | ForEach-Object { "$($_.name)=$($_.mf1)" }) -join ', ')"

# Mandatory regen: batch1 champion learn-temp (old CSV was corrupt)
Run-Predict "auto_cv_learntemp" $learnTemp ""

# 7-seed predict top 4 aggressive evals (>= 4 models as requested)
$predictMap = @{
    "ag_lt_w07"     = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.7 --learn-temp"
    "ag_lt_nr3"     = "$learnTemp --neg-ratio 3"
    "ag_lt_nsbag"   = "$learnTemp --neg-seed 100"
    "ag_lt_h256"    = "$learnTemp --hidden 256"
    "ag_lt_heads8"  = "$learnTemp --heads 8"
    "ag_meta_ssl"   = "--coauthor --cociteauthor --ssl-mode meta --ssl-weight 0.5"
}
$predExtra = @{
    "ag_lt_h256" = " --batch 1024 --ssl-bs 1024"
}

$top4 = $ranked | Select-Object -First 4
foreach ($t in $top4) {
    $pname = "auto_$($t.name)"
    $cfg = $predictMap[$t.name]
    $extra = if ($predExtra.ContainsKey($t.name)) { $predExtra[$t.name] } else { "" }
    if ($cfg) { Run-Predict $pname $cfg $extra }
}

# Aggressive decorrelated pool: top2 aggressive + crossview pure + v20 dropout
$poolNames = @()
foreach ($t in ($ranked | Select-Object -First 2)) { $poolNames += "auto_$($t.name)" }
if (Test-Path "outputs/scores/auto_d13_pure.npy") { $poolNames += "auto_d13_pure" }
if (Test-Path "outputs/scores/auto_d13_v20.npy") { $poolNames += "auto_d13_v20" }
if ($poolNames.Count -ge 2) {
    Wait-Gpu
    Log "blend aggressive_pool names=$($poolNames -join ',')"
    & $py -u tools/blend_submission.py --names @($poolNames) --out auto_d13_aggressive_pool --frac-pos 0.495 2>&1 | Tee-Object -FilePath $plog -Append
}

# Write candidate doc
$table = ($results | Sort-Object mf1 -Descending | ForEach-Object {
    "| $($_.name) | $($_.mf1) | $($_.sharp) | $($_.note) |"
}) -join "`n"
@(
"# Aggressive auto-screen day13 (target public >0.965)",
"",
"Rationale: stack batch1 learn-temp (0.9488) + d13_sslw07 (0.9486) + v23 decorrelation axes.",
"Held-out ~0.9527 pool -> public ~0.962; need new decorrelated members or ~0.953+ solo for 0.965.",
"",
"| config | TEST_mF1 | sharp | note |",
"| --- | --- | --- | --- |",
$table,
"",
"Submissions: auto_cv_learntemp.csv + auto_ag_*.csv + auto_d13_aggressive_pool.csv"
) | Set-Content "outputs/auto_candidates_20260613_aggressive.md" -Encoding utf8

Log "========== AGGRESSIVE DONE =========="

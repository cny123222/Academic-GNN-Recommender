# Overnight pipeline 2026-06-12: finish batch1/2, 6 new evals, predict, PRs, validate.
$ErrorActionPreference = "Continue"
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = "D:\projects\Academic-GNN-Recommender"
Set-Location $root
$plog = "outputs/pipeline_20260612.log"
$evalBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"
$predBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit"
$baseCv = "--coauthor --cociteauthor --ssl-mode crossview"
$expectedRows = 2047262
$results = @()

function Log($m) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$ts $m" | Tee-Object -FilePath $plog -Append
}

function Kill-GpuJobs {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -EA SilentlyContinue |
        Where-Object { $_.CommandLine -match "eval_cnsgnn|predict_cnsgnn" } |
        ForEach-Object { Log "KILL pid $($_.ProcessId)"; Stop-Process -Id $_.ProcessId -Force -EA SilentlyContinue }
    Start-Sleep -Seconds 5
}

function Parse-EvalLog($logPath) {
    if (-not (Test-Path $logPath)) { return $null }
    $c = Get-Content $logPath -Encoding utf8 -Raw -EA SilentlyContinue
    if ($c -notmatch "ENSEMBLE\(3\)") { return $null }
    $agg = "mean"; $mf1 = "?"
    if ($c -match "BEST agg=(\w+) select-tuned_mF1=([\d.]+)") { $agg = $Matches[1]; $mf1 = $Matches[2] }
    $sharp = "?"
    if ($c -match "sharpness \(mean-agg\): frac in \[0\.4,0\.6\]=([\d.]+)") { $sharp = $Matches[1] }
    return @{ mf1 = $mf1; agg = $agg; sharp = $sharp }
}

function Run-Eval($name, $configArgs, [switch]$Dump) {
    $log = "outputs/eval_$name.log"
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "ENSEMBLE\(3\)" -Quiet -EA SilentlyContinue)) {
        Log "SKIP eval $name (done)"
        return Parse-EvalLog $log
    }
    Log "START eval $name"
    "NOTE: overnight 3-seed eval $(Get-Date -Format u)" | Set-Content -Path $log -Encoding utf8
    $extra = if ($Dump) { " --dump $name" } else { "" }
    $argList = ($configArgs + $extra + " " + $evalBs).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Log "RETRY eval $name batch=1024 (exit $LASTEXITCODE)"
        $argList = ($configArgs + $extra + " --batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2").Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
        & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    }
    Log "DONE eval $name exit=$LASTEXITCODE"
    return Parse-EvalLog $log
}

function Run-Predict($name, $configArgs) {
    $csv = "outputs/submissions/$name.csv"
    if (Test-Path $csv) {
        Log "SKIP predict $name ($((Get-Item $csv).Length)B)"
        return
    }
    Log "START predict $name"
    $argList = ($configArgs + " " + $predBs + " --name " + $name).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/predict_cnsgnn.py @argList 2>&1 | Tee-Object -FilePath $plog -Append
    if (-not (Test-Path $csv)) {
        Log "RETRY predict $name batch=1024"
        $argList = ($configArgs + " --batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2 3 4 5 6 --ens-agg logit --name " + $name).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
        & $py -u tools/predict_cnsgnn.py @argList 2>&1 | Tee-Object -FilePath $plog -Append
    }
    if (Test-Path $csv) { Log "DONE predict $name $((Get-Item $csv).Length)B" } else { Log "FAIL predict $name" }
}

function Test-Csv($path) {
    if (-not (Test-Path $path)) { Log "VALIDATE MISSING $path"; return }
    $lines = (Get-Content $path | Measure-Object -Line).Lines - 1
    $pos = (Import-Csv $path | Where-Object { $_.Predicted -eq "1" } | Measure-Object).Count
    $frac = if ($lines -gt 0) { [math]::Round($pos / $lines, 4) } else { 0 }
    $ok = ($lines -eq $expectedRows) -and ($frac -ge 0.46) -and ($frac -le 0.52)
    Log "VALIDATE $([IO.Path]::GetFileName($path)): rows=$lines frac=$frac $(if($ok){'PASS'}else{'WARN'})"
}

function Git-CommitPush($branch, $files, $msg) {
    git checkout main 2>&1 | Tee-Object -FilePath $plog -Append
    git pull origin main 2>&1 | Tee-Object -FilePath $plog -Append
    git checkout -B $branch 2>&1 | Tee-Object -FilePath $plog -Append
    git add @files 2>&1 | Tee-Object -FilePath $plog -Append
    git -c user.name="cny123222" -c user.email="cny123222@sjtu.edu.cn" commit -m $msg 2>&1 | Tee-Object -FilePath $plog -Append
    git push -u origin $branch 2>&1 | Tee-Object -FilePath $plog -Append
    Log "PUSHED $branch"
}

Log "========== OVERNIGHT START $(Get-Date -Format u) =========="
Log "git: $(git branch --show-current) @ $(git rev-parse --short HEAD)"

# Step 0: clean GPU
Kill-GpuJobs

# --- Step 1: finish incomplete ---
Log "--- STEP 1: finish batch1/2 ---"
Run-Predict "auto_cv_learntemp" "$baseCv --ssl-weight 0.5 --learn-temp"
Run-Predict "auto_cv_heads4" "$baseCv --ssl-weight 0.5 --heads 4"

Run-Eval "cv_relfusion_learntemp" "$baseCv --ssl-weight 0.5 --rel-fusion --learn-temp"
Run-Predict "auto_cv_sslw03" "$baseCv --ssl-weight 0.3"
Run-Predict "auto_cv_relfusion_learntemp" "$baseCv --ssl-weight 0.5 --rel-fusion --learn-temp"

# batch2 docs
$ssl = Parse-EvalLog "outputs/eval_cv_sslw03.log"
$rlt = Parse-EvalLog "outputs/eval_cv_relfusion_learntemp.log"
@(
"# Auto-screen batch 2 (2026-06-12)",
"",
"| config | TEST_mF1 | sharp | status |",
"| --- | --- | --- | --- |",
"| crossview ssl-w=0.3 | $($ssl.mf1) | $($ssl.sharp) | eval |",
"| crossview rel-fusion+learn-temp | $($rlt.mf1) | $($rlt.sharp) | eval |",
"",
"Predict: auto_cv_sslw03.csv, auto_cv_relfusion_learntemp.csv (7-seed logit)."
) | Set-Content "outputs/auto_candidates_20260612_batch2.md" -Encoding utf8

# append batch2 to experiments.md if missing
$em = Get-Content experiments.md -Raw
if ($em -notmatch "auto-screen-2026-06-12-batch2") {
    @"

### Auto-screen batch 2 (2026-06-12)
| 2026-06-12 | cnsgnn | crossview+ssl-w0.3 ens3 | $($ssl.mf1) | | | | | | auto-screen-2026-06-12-batch2; sharp=$($ssl.sharp) |
| 2026-06-12 | cnsgnn | crossview+relfusion+learntemp ens3 | $($rlt.mf1) | | | | | | auto-screen-2026-06-12-batch2; sharp=$($rlt.sharp) |
"@ | Add-Content experiments.md -Encoding utf8
}

Git-CommitPush "feat/crossview-batch2-2026-06-12" @(
    "experiments.md", "outputs/auto_candidates_20260612_batch2.md",
    "test_env/run_batch2_eval.ps1", "test_env/run_batch2_background.ps1",
    "test_env/run_pipeline_full.ps1", "test_env/run_overnight.ps1", "tools/blend_submission.py"
) "Auto-screen batch2 eval results and submission recipes"

# --- Step 2: parameter analysis (static) ---
Log "--- STEP 2: parameter analysis ---"
@(
"# Parameter analysis 2026-06-12",
"",
"## Champion",
"- **v20** (dropout SSL w=0.5): public **0.96151**, held-out ~0.9523 (7-seed)",
"- **crossview** (Path 2): held-out **0.9525** (7-seed), best single SSL variant",
"",
"## Batch1 (3-seed held-out)",
"| config | TEST_mF1 | sharp |",
"| crossview+rel-fusion | 0.9482 | 0.019 |",
"| crossview+learn-temp | **0.9488** | 0.020 |",
"| crossview+heads4 | 0.9482 | 0.021 |",
"",
"## Batch2",
"| crossview ssl-w=0.3 | $($ssl.mf1) | $($ssl.sharp) |",
"| crossview rel-fusion+learn-temp | $($rlt.mf1) | $($rlt.sharp) |",
"",
"## REJECTED (do not retry)",
"id-emb, focal, hard-neg, magnn-enc, featsim, item-CF, 2-hop, content blends, HP flat at ceiling",
"",
"## Transfer",
"Held-out -> public ~**0.1x** since v19->v20 (+0.0005 held-out -> +0.00009 board).",
"CNS-GNN family board-capped ~0.9615-0.9616."
) | Set-Content "outputs/parameter_analysis_20260612.md" -Encoding utf8

# --- Step 3: 6 new overnight evals ---
Log "--- STEP 3: overnight 6 evals ---"
$overnight = @(
    @{ n = "cv_pure"; a = "$baseCv --ssl-weight 0.5"; dump = $false },
    @{ n = "cv_sslw07"; a = "$baseCv --ssl-weight 0.7"; dump = $false },
    @{ n = "cv_negratio3"; a = "$baseCv --ssl-weight 0.5 --neg-ratio 3"; dump = $false },
    @{ n = "cv_ssltemp015"; a = "$baseCv --ssl-weight 0.5 --ssl-temp 0.15"; dump = $false },
    @{ n = "cv_crossview7_dump"; a = "$baseCv --ssl-weight 0.5"; dump = $true },
    @{ n = "cv_sslw5_dump"; a = "$baseCv --ssl-weight 0.5 --ssl-mode dropout"; dump = $true }
)
$onResults = @()
foreach ($c in $overnight) {
    $r = Run-Eval $c.n $c.a -Dump:$c.dump
    if ($r) { $onResults += [PSCustomObject]@{ name = $c.n; mf1 = $r.mf1; sharp = $r.sharp } }
}

# pool2 combine_ens
if ((Test-Path "logs/cv_crossview7_dump.npz") -and (Test-Path "logs/cv_sslw5_dump.npz")) {
    Log "combine_ens pool2"
    & $py -u tools/combine_ens.py --names cv_crossview7_dump cv_sslw5_dump 2>&1 | Tee-Object -FilePath $plog -Append
}

# --- Step 4: predict top overnight + pools ---
Log "--- STEP 4: overnight predicts ---"
Run-Predict "auto_cv_pure" "$baseCv --ssl-weight 0.5"
foreach ($c in @("cv_sslw07","cv_negratio3","cv_ssltemp015")) {
    $a = switch ($c) {
        "cv_sslw07" { "$baseCv --ssl-weight 0.7" }
        "cv_negratio3" { "$baseCv --ssl-weight 0.5 --neg-ratio 3" }
        "cv_ssltemp015" { "$baseCv --ssl-weight 0.5 --ssl-temp 0.15" }
    }
    Run-Predict "auto_$c" $a
}

# v20 dropout + crossview pool (decorrelated SSL modes)
Run-Predict "auto_v20_champion" "--coauthor --cociteauthor --ssl-weight 0.5"
if ((Test-Path "outputs/scores/auto_v20_champion.npy") -and (Test-Path "outputs/scores/auto_cv_pure.npy")) {
    Log "blend v20_xview_logit"
    & $py -u tools/blend_submission.py --names auto_v20_champion auto_cv_pure --out auto_cv_v20_xview_logit --frac-pos 0.49 2>&1 | Tee-Object -FilePath $plog -Append
    Log "blend pool2 (crossview + dropout ssl)"
    & $py -u tools/blend_submission.py --names auto_cv_pure auto_v20_champion --out auto_cv_pool2 --frac-pos 0.49 2>&1 | Tee-Object -FilePath $plog -Append
}

# overnight experiments.md rows
foreach ($r in $onResults) {
    if ((Get-Content experiments.md -Raw) -notmatch $r.name) {
        "| 2026-06-12 | cnsgnn | $($r.name) ens3 | $($r.mf1) | | | | | | auto-screen-overnight-2026-06-12; sharp=$($r.sharp) |" |
            Add-Content experiments.md -Encoding utf8
    }
}

$onTable = ($onResults | ForEach-Object { "| $($_.name) | $($_.mf1) | $($_.sharp) |" }) -join "`n"
@(
"# Overnight auto-screen 2026-06-12",
"",
"| eval | TEST_mF1 | sharp |",
$onTable,
"",
"Submissions: outputs/submissions/auto_*.csv",
"PR compare: https://github.com/cny123222/Academic-GNN-Recommender/compare/main...feat/crossview-overnight-2026-06-12"
) | Set-Content "outputs/auto_candidates_20260612_overnight.md" -Encoding utf8

# --- Step 5: PR#3 ---
Log "--- STEP 5: PR#3 overnight ---"
Git-CommitPush "feat/crossview-overnight-2026-06-12" @(
    "experiments.md", "outputs/parameter_analysis_20260612.md",
    "outputs/auto_candidates_20260612_overnight.md", "tools/blend_submission.py", "test_env/run_overnight.ps1"
) "Overnight crossview auto-screen: 6 new configs + analysis"

# --- Step 6: validate all CSVs ---
Log "--- STEP 6: validate ---"
Get-ChildItem "outputs/submissions/auto_*.csv" -EA SilentlyContinue | ForEach-Object { Test-Csv $_.FullName }

Log "========== OVERNIGHT DONE $(Get-Date -Format u) =========="
Log "PR#2: https://github.com/cny123222/Academic-GNN-Recommender/compare/main...feat/crossview-batch2-2026-06-12"
Log "PR#3: https://github.com/cny123222/Academic-GNN-Recommender/compare/main...feat/crossview-overnight-2026-06-12"

#补跑缺失 held-out F1：solo eval + --dump，再用 combine_ens 算 pool F1。
$ErrorActionPreference = "Continue"
$py = "C:\Users\24758\miniconda3\envs\ds-gnn\python.exe"
$root = "D:\projects\Academic-GNN-Recommender"
Set-Location $root
$plog = "outputs/pipeline_missing_eval.log"
$evalBs = "--batch 2048 --ssl-bs 2048 --ens-seeds 0 1 2"

function Log($m) { $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"; "$ts $m" | Tee-Object -FilePath $plog -Append }

function Wait-Gpu {
    while ($true) {
        $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -EA SilentlyContinue |
            Where-Object { $_.CommandLine -match "eval_cnsgnn|predict_cnsgnn|combine_ens" }
        if (-not $p) { break }
        Log "GPU/CPU busy; wait 60s"
        Start-Sleep 60
    }
}

function Parse-EvalLog($logPath) {
    if (-not (Test-Path $logPath)) { return $null }
    $c = [System.IO.File]::ReadAllText($logPath)
    if ($c -notmatch "ENSEMBLE\(3\)" -or $c -notmatch "coauthor precompute") { return $null }
    $mf1 = 0.0; $sharp = 0.0; $agg = "mean"
    if ($c -match "BEST agg=(\w+) select-tuned_mF1=([\d.]+)") { $agg = $Matches[1]; $mf1 = [double]$Matches[2] }
    if ($c -match "sharpness \(mean-agg\): frac in \[0\.4,0\.6\]=([\d.]+)") { $sharp = [double]$Matches[1] }
    return @{ mf1 = $mf1; sharp = $sharp; agg = $agg }
}

function Run-EvalDump($dumpName, $configArgs) {
    $log = "outputs/eval_$dumpName.log"
    $npz = "logs/$dumpName.npz"
    if ((Test-Path $npz) -and (Parse-EvalLog $log)) {
        Log "SKIP eval+dump $dumpName (npz+log OK)"
        return Parse-EvalLog $log
    }
    Wait-Gpu
    Log "START eval+dump $dumpName"
    "NOTE: missing-eval dump $(Get-Date -Format u)" | Set-Content $log -Encoding utf8
    $argList = ($configArgs + " --dump $dumpName " + $evalBs).Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
    & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Log "RETRY $dumpName batch=1024"
        $argList = ($configArgs + " --dump $dumpName --batch 1024 --ssl-bs 1024 --ens-seeds 0 1 2").Split(" ", [StringSplitOptions]::RemoveEmptyEntries)
        & $py -u tools/eval_cnsgnn.py @argList 2>&1 | Add-Content -Path $log -Encoding utf8
    }
    Log "DONE eval+dump $dumpName exit=$LASTEXITCODE npz=$(Test-Path $npz)"
    return Parse-EvalLog $log
}

function Run-Combine($label, [string[]]$names) {
    Wait-Gpu
    Log "START combine_ens $label names=$($names -join ',')"
    $clog = "outputs/combine_$label.log"
    & $py -u tools/combine_ens.py --names @names 2>&1 | Tee-Object -FilePath $clog
    Log "DONE combine_ens $label"
}

Log "========== MISSING EVAL START =========="

$baseCv = "--coauthor --cociteauthor --ssl-mode crossview --ssl-weight 0.5"
$learnTemp = "$baseCv --learn-temp"

# Solo + dump for pool members and v20
$jobs = @(
    @{ dump = "d13_pure";     args = $baseCv },
    @{ dump = "d13_v20";      args = "--coauthor --cociteauthor --ssl-weight 0.5" },
    @{ dump = "ag_lt_heads8"; args = "$learnTemp --heads 8" },
    @{ dump = "ag_lt_nr3";    args = "$learnTemp --neg-ratio 3" }
)
foreach ($j in $jobs) { Run-EvalDump $j.dump $j.args | Out-Null }

# Pool held-out F1 (same protocol as Day8/v23)
Run-Combine "d13_pool2" @("d13_pure", "d13_v20")
Run-Combine "d13_aggressive_pool" @("ag_lt_heads8", "ag_lt_nr3", "d13_pure", "d13_v20")

Log "========== MISSING EVAL DONE =========="

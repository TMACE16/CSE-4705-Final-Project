# Travel-time experiment, phase 1: validation days only (baselines, threshold tuning,
# DQN penalty sweep, penalty choice). Test days are run separately afterwards.
# Run from the bikerl_traveltime folder.
$ErrorActionPreference = "Continue"
$py = "C:\Users\berge\anaconda3\envs\bikerl\python.exe"
Remove-Item Env:BIKERL_ROOT -ErrorAction SilentlyContinue
Remove-Item Env:BIKERL_DISTANCE_COST -ErrorAction SilentlyContinue
$logs = "results_traveltime\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$status = "$logs\phase1_status.txt"

function Invoke-Step($name, $argList) {
    $log = "$logs\$name.log"
    $t0 = Get-Date
    & $py -u @argList *> $log
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    "$(Get-Date -Format s) $name exit=$code min=$mins" | Out-File -Append -Encoding utf8 $status
}

foreach ($speed in @("10", "15", "25")) {
    $env:BIKERL_TRAVEL_SPEED = $speed
    Invoke-Step "speed${speed}_baselines_val" @("-m", "scripts.run_baselines", "--counts", "30", "--splits", "val")
    Invoke-Step "speed${speed}_tune_val" @("-m", "scripts.tune_threshold", "--counts", "30")
    foreach ($pen in @("0.1", "0.4", "0.7", "1.0")) {
        foreach ($seed in @("0", "1", "2")) {
            Invoke-Step "speed${speed}_dqn_pen${pen}_seed${seed}" @("-m", "scripts.train_dqn", "--stations", "30",
                "--action-mode", "ranked", "--features", "full", "--move-penalties", $pen, "--seeds", $seed)
        }
    }
    Invoke-Step "speed${speed}_analyze_val" @("-m", "scripts.analyze_tradeoff", "--stations", "30", "--split", "val")
}
"$(Get-Date -Format s) PHASE1 DONE" | Out-File -Append -Encoding utf8 $status

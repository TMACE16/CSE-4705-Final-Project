# Travel-time experiment, phase 2: test days, run once after phase 1 has frozen every choice.
# Run from the bikerl_traveltime folder.
$ErrorActionPreference = "Continue"
$py = "C:\Users\berge\anaconda3\envs\bikerl\python.exe"
Remove-Item Env:BIKERL_ROOT -ErrorAction SilentlyContinue
Remove-Item Env:BIKERL_DISTANCE_COST -ErrorAction SilentlyContinue
$logs = "results_traveltime\logs"
$status = "$logs\phase2_status.txt"

function Invoke-Step($name, $argList) {
    $log = "$logs\$name.log"
    & $py -u @argList *> $log
    "$(Get-Date -Format s) $name exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 $status
}

foreach ($speed in @("10", "15", "25")) {
    $env:BIKERL_TRAVEL_SPEED = $speed
    Invoke-Step "speed${speed}_baselines_test" @("-m", "scripts.run_baselines", "--counts", "30", "--splits", "test")
    Invoke-Step "speed${speed}_tune_test" @("-m", "scripts.tune_threshold", "--counts", "30", "--evaluate-test")
    Invoke-Step "speed${speed}_analyze_test" @("-m", "scripts.analyze_tradeoff", "--stations", "30", "--split", "test")
}
"$(Get-Date -Format s) PHASE2 DONE" | Out-File -Append -Encoding utf8 $status

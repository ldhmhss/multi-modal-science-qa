$ErrorActionPreference = "Stop"
$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $projectRoot

$agentPython = Join-Path $env:USERPROFILE ".conda\envs\agent\python.exe"
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (Test-Path $agentPython) {
    $pythonExe = $agentPython
} elseif (Test-Path $venvPython) {
    $pythonExe = $venvPython
} else {
    throw "No Python runtime found. Expected conda env 'agent' or .venv."
}

$env:PYTHONPATH = $projectRoot

Write-Host "[eval] Offline benchmark..."
& $pythonExe -m src.eval.offline_benchmark --output (Join-Path $projectRoot "logs\offline_benchmark.json")

Write-Host "[eval] Online metrics..."
& $pythonExe -m src.eval.online_metrics --output (Join-Path $projectRoot "logs\online_metrics.json")

Write-Host "[eval] Done."

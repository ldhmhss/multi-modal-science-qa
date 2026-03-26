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

Write-Host "[trace] Running full chain trace..."
& $pythonExe -m src.eval.full_chain_trace @args
if ($LASTEXITCODE -ne 0) {
    throw "full_chain_trace failed with exit code $LASTEXITCODE"
}
Write-Host "[trace] Done."

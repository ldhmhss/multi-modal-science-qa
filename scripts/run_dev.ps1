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

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
}

$env:PYTHONPATH = $projectRoot
& $pythonExe -m app.simple_server

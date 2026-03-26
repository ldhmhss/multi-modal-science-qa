$ErrorActionPreference = "Stop"
$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $projectRoot

$venvPath = Join-Path $projectRoot ".venv"
$pythonExe = Join-Path $venvPath "Scripts\python.exe"

if (-not (Test-Path $venvPath)) {
    Write-Host "[init] Creating virtual environment..."
    python -m venv $venvPath
}

Write-Host "[init] Upgrading pip..."
& $pythonExe -m pip install --upgrade pip

Write-Host "[init] Installing project dependencies..."
& $pythonExe -m pip install -e ".[dev]"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[init] Created .env from .env.example"
}

if (-not (Test-Path ".chroma")) { New-Item -ItemType Directory ".chroma" | Out-Null }
if (-not (Test-Path "logs")) { New-Item -ItemType Directory "logs" | Out-Null }

Write-Host "[init] Done."
Write-Host "[next] Run scripts\\run_dev.ps1"

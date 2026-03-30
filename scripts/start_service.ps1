$ErrorActionPreference = "Stop"
$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$controlScript = Join-Path $PSScriptRoot "service_control.ps1"

& $controlScript -Action start

$publicUrlFile = Join-Path $projectRoot "logs\public_url.txt"
if (Test-Path $publicUrlFile) {
    $url = (Get-Content $publicUrlFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
    if ($url) {
        Write-Output "Access URL: $url"
        exit 0
    }
}

Write-Warning "Service started, but no public URL found yet. Run '.\\scripts\\service_control.ps1 -Action status' to check."

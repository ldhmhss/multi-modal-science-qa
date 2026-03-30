param(
    [string]$Hostname,
    [string]$Token,
    [string]$EnvFilePath
)

$ErrorActionPreference = "Stop"

$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$envFile = if ($EnvFilePath) { $EnvFilePath } else { Join-Path $projectRoot ".env" }

if (-not (Test-Path $envFile)) {
    $envExample = Join-Path $projectRoot ".env.example"
    if (Test-Path $envExample) {
        Copy-Item -Path $envExample -Destination $envFile -Force
    } else {
        New-Item -Path $envFile -ItemType File -Force | Out-Null
    }
}

if (-not $Hostname) {
    $Hostname = Read-Host "Enter hostname (example: qa.example.com)"
}
if (-not $Token) {
    $Token = Read-Host "Enter Cloudflare tunnel token"
}

$Hostname = ([string]$Hostname).Trim().ToLowerInvariant()
$Token = ([string]$Token).Trim()

if (-not $Hostname) {
    throw "Hostname is required."
}
if (-not $Token) {
    throw "Token is required."
}
if ($Hostname -notmatch '^[a-z0-9][-a-z0-9.]*[a-z0-9]$') {
    throw "Invalid hostname format: $Hostname"
}

function Set-Or-AddEnvKey {
    param(
        [string]$Path,
        [string]$Key,
        [string]$Value
    )

    $lines = Get-Content -Path $Path -ErrorAction SilentlyContinue
    if (-not $lines) {
        $lines = @()
    }

    $prefix = "$Key="
    $updated = $false

    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = [string]$lines[$i]
        if ($line.TrimStart().StartsWith($prefix)) {
            $lines[$i] = "$prefix$Value"
            $updated = $true
            break
        }
    }

    if (-not $updated) {
        if ($lines.Count -gt 0 -and $lines[-1] -ne "") {
            $lines += ""
        }
        $lines += "$prefix$Value"
    }

    Set-Content -Path $Path -Value $lines -Encoding UTF8
}

Set-Or-AddEnvKey -Path $envFile -Key "CF_TUNNEL_HOSTNAME" -Value $Hostname
Set-Or-AddEnvKey -Path $envFile -Key "CF_TUNNEL_TOKEN" -Value $Token

Write-Output "Named tunnel config saved:"
Write-Output "  CF_TUNNEL_HOSTNAME=$Hostname"
Write-Output "  CF_TUNNEL_TOKEN=<hidden>"
Write-Output ""
Write-Output "Next:"
Write-Output "  1) python docker_service.py"
Write-Output "  2) Choose menu 2 (temporary stop) if service is running"
Write-Output "  3) Choose menu 1 (start) to run in named tunnel mode"

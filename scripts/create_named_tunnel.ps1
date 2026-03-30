[CmdletBinding()]
param(
    [string]$TunnelName = "science-qa-rag-platform",
    [string]$Hostname,
    [switch]$SkipLogin,
    [string]$CloudflaredPath
)

$ErrorActionPreference = "Stop"
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $false
}

function Resolve-CloudflaredExe {
    param([string]$PreferredPath)

    if ($PreferredPath) {
        if (Test-Path $PreferredPath) {
            return $PreferredPath
        }
        throw "CloudflaredPath does not exist: $PreferredPath"
    }

    $fromPath = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($fromPath -and (Test-Path $fromPath.Source)) {
        return $fromPath.Source
    }

    $fallbacks = @(
        "C:\Users\mhss\AppData\Local\Microsoft\WinGet\Packages\Cloudflare.cloudflared_Microsoft.Winget.Source_8wekyb3d8bbwe\cloudflared.exe",
        "C:\Program Files\Cloudflared\cloudflared.exe"
    )
    foreach ($path in $fallbacks) {
        if (Test-Path $path) {
            return $path
        }
    }

    throw "cloudflared.exe not found. Please install cloudflared first."
}

function Invoke-Cloudflared {
    param(
        [string]$Exe,
        [string[]]$CommandArgs,
        [switch]$Quiet
    )

    $outFile = [System.IO.Path]::GetTempFileName()
    $errFile = [System.IO.Path]::GetTempFileName()
    try {
        $proc = Start-Process -FilePath $Exe -ArgumentList $CommandArgs -RedirectStandardOutput $outFile -RedirectStandardError $errFile -Wait -PassThru
        $stdout = (Get-Content -Path $outFile -ErrorAction SilentlyContinue | Out-String).Trim()
        $stderr = (Get-Content -Path $errFile -ErrorAction SilentlyContinue | Out-String).Trim()
        if (-not $Quiet) {
            if ($stdout) { Write-Output $stdout }
            if ($stderr) { Write-Output $stderr }
        }
        return [pscustomobject]@{
            ExitCode = $proc.ExitCode
            StdOut = $stdout
            StdErr = $stderr
            Output = ($stdout + "`n" + $stderr).Trim()
        }
    } finally {
        Remove-Item -Path $outFile, $errFile -Force -ErrorAction SilentlyContinue
    }
}

if (-not $Hostname) {
    $Hostname = Read-Host "Enter hostname to bind (example: qa.example.com)"
}

$TunnelName = ([string]$TunnelName).Trim()
$Hostname = ([string]$Hostname).Trim().ToLowerInvariant()

if (-not $TunnelName) {
    throw "TunnelName is required."
}
if (-not $Hostname) {
    throw "Hostname is required."
}
if ($Hostname -notmatch '^[a-z0-9][-a-z0-9.]*[a-z0-9]$') {
    throw "Invalid hostname format: $Hostname"
}

$cloudflaredExe = Resolve-CloudflaredExe -PreferredPath $CloudflaredPath
$setupScript = Join-Path $PSScriptRoot "setup_named_tunnel.ps1"

if (-not $SkipLogin) {
    Write-Output "Step 1/5: Cloudflare login (browser may open)..."
    $login = Invoke-Cloudflared -Exe $cloudflaredExe -CommandArgs @("tunnel", "login")
    if ($login.ExitCode -ne 0) {
        throw "cloudflared tunnel login failed.`n$($login.Output)"
    }
} else {
    Write-Output "Step 1/5: Skip login by request (-SkipLogin)."
}

Write-Output "Step 2/5: Ensure tunnel exists: $TunnelName"
$info = Invoke-Cloudflared -Exe $cloudflaredExe -CommandArgs @("tunnel", "info", $TunnelName) -Quiet
if ($info.ExitCode -ne 0) {
    $create = Invoke-Cloudflared -Exe $cloudflaredExe -CommandArgs @("tunnel", "create", $TunnelName)
    if ($create.ExitCode -ne 0) {
        if ($SkipLogin) {
            throw "cloudflared tunnel create failed while -SkipLogin is enabled. You may not be logged in yet. Run again without -SkipLogin.`n$($create.Output)"
        }
        throw "cloudflared tunnel create failed.`n$($create.Output)"
    }
} else {
    Write-Output "Tunnel already exists, skip create."
}

Write-Output "Step 3/5: Route DNS hostname to tunnel..."
$route = Invoke-Cloudflared -Exe $cloudflaredExe -CommandArgs @("tunnel", "route", "dns", $TunnelName, $Hostname)
if ($route.ExitCode -ne 0) {
    throw "cloudflared tunnel route dns failed. Ensure this domain is managed by your Cloudflare account.`n$($route.Output)"
}

Write-Output "Step 4/5: Fetch tunnel token..."
$tokenRes = Invoke-Cloudflared -Exe $cloudflaredExe -CommandArgs @("tunnel", "token", $TunnelName) -Quiet
if ($tokenRes.ExitCode -ne 0) {
    throw "Failed to fetch tunnel token.`n$($tokenRes.Output)"
}
$token = ($tokenRes.StdOut -split "`r?`n" | Select-Object -First 1).Trim()
if (-not $token) {
    throw "Failed to fetch tunnel token (empty output)."
}

Write-Output "Step 5/5: Save token and hostname into .env..."
& powershell -NoProfile -ExecutionPolicy Bypass -File $setupScript -Hostname $Hostname -Token $token
if ($LASTEXITCODE -ne 0) {
    throw "Failed to save named tunnel config."
}

Write-Output ""
Write-Output "Named tunnel is ready."
Write-Output "Now run: python docker_service.py"
Write-Output "Then choose menu 1 to start service in named tunnel mode."

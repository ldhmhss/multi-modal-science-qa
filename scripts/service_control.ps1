param(
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "status",
    [switch]$Build,
    [switch]$Down
)

$ErrorActionPreference = "Stop"
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $projectRoot

$logsDir = Join-Path $projectRoot "logs"
New-Item -ItemType Directory -Force $logsDir | Out-Null

$tunnelOutLog = Join-Path $logsDir "cloudflared_quick_tunnel.out.log"
$tunnelErrLog = Join-Path $logsDir "cloudflared_quick_tunnel.err.log"
$tunnelPidFile = Join-Path $logsDir "cloudflared.pid"
$publicUrlFile = Join-Path $logsDir "public_url.txt"
$envFile = Join-Path $projectRoot ".env"
$composeBaseFile = Join-Path $projectRoot "docker-compose.yml"
$composeDevFile = Join-Path $projectRoot "docker-compose.dev.yml"

function Get-ConfigValue {
    param([string]$Name)
    $fromEnv = Get-Item -Path "Env:$Name" -ErrorAction SilentlyContinue
    if ($fromEnv -and $fromEnv.Value -and $fromEnv.Value.Trim()) {
        return $fromEnv.Value.Trim()
    }
    if (-not (Test-Path $envFile)) {
        return $null
    }
    $pattern = "^\s*" + [regex]::Escape($Name) + "\s*=\s*(.*)\s*$"
    foreach ($line in Get-Content $envFile -ErrorAction SilentlyContinue) {
        $raw = [string]$line
        if (-not $raw.Trim() -or $raw.TrimStart().StartsWith("#")) {
            continue
        }
        $m = [regex]::Match($raw, $pattern)
        if (-not $m.Success) {
            continue
        }
        $value = [string]$m.Groups[1].Value
        return $value.Trim().Trim("'`"")
    }
    return $null
}

function Get-IntConfigValue {
    param(
        [string]$Name,
        [int]$DefaultValue,
        [int]$MinValue = 0,
        [int]$MaxValue = 3600
    )
    $raw = Get-ConfigValue -Name $Name
    if (-not $raw) {
        return $DefaultValue
    }
    $parsed = 0
    if (-not [int]::TryParse($raw.Trim(), [ref]$parsed)) {
        return $DefaultValue
    }
    if ($parsed -lt $MinValue) {
        return $MinValue
    }
    if ($parsed -gt $MaxValue) {
        return $MaxValue
    }
    return $parsed
}

function Get-BoolConfigValue {
    param(
        [string]$Name,
        [bool]$DefaultValue = $false
    )
    $raw = Get-ConfigValue -Name $Name
    if (-not $raw) {
        return $DefaultValue
    }
    $value = $raw.Trim().ToLowerInvariant()
    if ($value -in @("1", "true", "yes", "y", "on")) {
        return $true
    }
    if ($value -in @("0", "false", "no", "n", "off")) {
        return $false
    }
    return $DefaultValue
}

function Resolve-DockerExe {
    $fromPath = Get-Command docker -ErrorAction SilentlyContinue
    if ($fromPath -and (Test-Path $fromPath.Source)) {
        return $fromPath.Source
    }
    $fallback = "C:\Program Files\Docker\Docker\resources\bin\docker.exe"
    if (Test-Path $fallback) {
        return $fallback
    }
    throw "docker.exe not found. Please install/start Docker Desktop first."
}

function Resolve-DockerDesktopApp {
    $fallback = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (Test-Path $fallback) {
        return $fallback
    }
    return $null
}

function Resolve-CloudflaredExe {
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
    return $null
}

function Resolve-ComposeMode {
    $raw = Get-ConfigValue -Name "DOCKER_COMPOSE_MODE"
    if (-not $raw -or -not $raw.Trim()) {
        return "dev"
    }
    $value = $raw.Trim().ToLowerInvariant()
    if ($value -in @("prod", "production")) {
        return "prod"
    }
    return "dev"
}

function Get-ComposePrefixArgs {
    param([string]$Mode)

    $prefix = @("compose", "-f", $composeBaseFile)
    if ($Mode -eq "dev" -and (Test-Path $composeDevFile)) {
        $prefix += @("-f", $composeDevFile)
    }
    return $prefix
}

function Invoke-NativeSafe {
    param(
        [string]$ExePath,
        [string[]]$CommandArgs,
        [switch]$CaptureOutput,
        [switch]$Quiet
    )

    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = @()
        if ($Quiet) {
            & $ExePath @CommandArgs 1>$null 2>$null
        } elseif ($CaptureOutput) {
            $output = @(& $ExePath @CommandArgs 2>&1)
        } else {
            & $ExePath @CommandArgs
        }
        $exitCode = [int]$LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousPreference
    }

    return [pscustomobject]@{
        ExitCode = $exitCode
        Output = $output
    }
}

function Ensure-DockerReady {
    param([string]$DockerExe)

    if (Test-DockerInfo -DockerExe $DockerExe) {
        return
    }

    [void](Invoke-NativeSafe -ExePath $DockerExe -CommandArgs @("desktop", "start", "--timeout", "120") -Quiet)
    if (Test-DockerInfo -DockerExe $DockerExe) {
        return
    }

    if ($script:dockerDesktopAppExe -and (Test-Path $script:dockerDesktopAppExe)) {
        try {
            Start-Process -FilePath $script:dockerDesktopAppExe | Out-Null
        } catch {
            # Ignore and continue polling.
        }
    }

    $deadline = (Get-Date).AddMinutes(2)
    do {
        Start-Sleep -Seconds 2
        if (Test-DockerInfo -DockerExe $DockerExe) {
            return
        }
    } while ((Get-Date) -lt $deadline)

    throw "Docker daemon is not ready. Please open Docker Desktop, wait until Engine is running, then retry."
}

function Test-DockerInfo {
    param([string]$DockerExe)
    $result = Invoke-NativeSafe -ExePath $DockerExe -CommandArgs @("info") -Quiet
    return ($result.ExitCode -eq 0)
}

function Get-TunnelPidFromFile {
    if (-not (Test-Path $tunnelPidFile)) {
        return $null
    }
    $raw = Get-Content $tunnelPidFile -ErrorAction SilentlyContinue
    if (-not $raw) {
        return $null
    }
    $pidText = ($raw | Select-Object -First 1).Trim()
    if ($pidText -match '^\d+$') {
        return [int]$pidText
    }
    return $null
}

function Test-TunnelProcessAlive {
    $tunnelPid = Get-TunnelPidFromFile
    if (-not $tunnelPid) {
        return $false
    }
    $proc = Get-Process -Id $tunnelPid -ErrorAction SilentlyContinue
    if (-not $proc) {
        return $false
    }
    return ($proc.ProcessName -ieq "cloudflared")
}

function Get-ExistingTunnelUrl {
    param(
        [switch]$AllowLogFallback
    )
    $tunnelAlive = Test-TunnelProcessAlive
    if ($tunnelAlive -and (Test-Path $publicUrlFile)) {
        $url = (Get-Content $publicUrlFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
        if ($url -match '^https://[a-z0-9][-a-z0-9.]*[a-z0-9]/?$') {
            return $url.TrimEnd("/")
        }
    }
    if (-not $AllowLogFallback -or -not $tunnelAlive) {
        return $null
    }
    foreach ($logPath in @($tunnelOutLog, $tunnelErrLog)) {
        if (-not (Test-Path $logPath)) {
            continue
        }
        $match = Select-String -Path $logPath -Pattern 'https://[-a-z0-9]+\.trycloudflare\.com' -AllMatches -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $match) {
            continue
        }
        $url = $match.Matches[0].Value.Trim().TrimEnd("/")
        if (-not $url) {
            continue
        }
        Set-Content -Path $publicUrlFile -Value $url -Encoding ASCII
        return $url
    }
    return $null
}

function Stop-Tunnel {
    param([switch]$Aggressive)

    $tunnelPid = Get-TunnelPidFromFile
    if ($tunnelPid) {
        $proc = Get-Process -Id $tunnelPid -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $tunnelPid -Force -ErrorAction SilentlyContinue
        }
    }

    $allowAggressive = $Aggressive.IsPresent -or (Get-BoolConfigValue -Name "CF_TUNNEL_AGGRESSIVE_KILL" -DefaultValue $false)
    if ($allowAggressive) {
        $cloudflaredProcs = Get-CimInstance Win32_Process -Filter "name='cloudflared.exe'" -ErrorAction SilentlyContinue
        foreach ($proc in $cloudflaredProcs) {
            $cmd = [string]$proc.CommandLine
            if (
                ($cmd -match "tunnel") -and (
                    ($cmd -match "--url" -and $cmd -match "localhost:8000") -or
                    ($cmd -match "run" -and $cmd -match "--token") -or
                    ($cmd -match "trycloudflare\.com")
                )
            ) {
                Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
            }
        }
    }

    Remove-Item $tunnelPidFile -Force -ErrorAction SilentlyContinue
    Remove-Item $publicUrlFile -Force -ErrorAction SilentlyContinue
}

function Start-Tunnel {
    param(
        [string]$CloudflaredExe,
        [string]$NamedTunnelToken,
        [string]$NamedTunnelHostname,
        [int]$QuickTunnelWaitSeconds = 12,
        [string]$QuickTunnelProtocol = "http2"
    )

    if (-not $CloudflaredExe) {
        Write-Warning "cloudflared not found. Service will run locally only."
        return $null
    }

    Stop-Tunnel

    Remove-Item $tunnelOutLog -Force -ErrorAction SilentlyContinue
    Remove-Item $tunnelErrLog -Force -ErrorAction SilentlyContinue

    $args = @("tunnel", "--url", "http://localhost:8000", "--no-autoupdate")
    if ($QuickTunnelProtocol -and ($QuickTunnelProtocol -notin @("auto", "default"))) {
        $args += @("--protocol", $QuickTunnelProtocol)
    }
    $mode = "quick"
    if ($NamedTunnelToken) {
        $args = @("tunnel", "run", "--token", $NamedTunnelToken)
        $mode = "named"
    }

    $proc = Start-Process `
        -FilePath $CloudflaredExe `
        -ArgumentList $args `
        -RedirectStandardOutput $tunnelOutLog `
        -RedirectStandardError $tunnelErrLog `
        -PassThru

    Set-Content -Path $tunnelPidFile -Value $proc.Id -Encoding ASCII

    if ($mode -eq "named" -and $NamedTunnelHostname) {
        $url = "https://" + $NamedTunnelHostname.Trim().TrimEnd("/")
        Set-Content -Path $publicUrlFile -Value $url -Encoding ASCII
        return $url
    }

    if ($QuickTunnelWaitSeconds -le 0) {
        return Get-ExistingTunnelUrl -AllowLogFallback
    }

    $url = $null
    $deadline = (Get-Date).AddSeconds($QuickTunnelWaitSeconds)
    do {
        Start-Sleep -Seconds 2
        $url = Get-ExistingTunnelUrl -AllowLogFallback
    } while ((-not $url) -and ((Get-Date) -lt $deadline))

    if ($url) {
        Set-Content -Path $publicUrlFile -Value $url -Encoding ASCII
        return $url
    }

    Write-Warning "Quick Tunnel URL not ready within $QuickTunnelWaitSeconds seconds. Tunnel will continue in background."
    return $null
}

function Invoke-Compose {
    param([string[]]$ComposeCmd)
    $result = Invoke-NativeSafe -ExePath $dockerExe -CommandArgs ($composePrefixArgs + $ComposeCmd) -CaptureOutput
    foreach ($line in $result.Output) {
        $text = [string]$line
        if ($text) {
            Write-Output $text
        }
    }
}

function Invoke-ComposeStrict {
    param(
        [string[]]$ComposeCmd,
        [string]$Purpose = "docker compose"
    )
    $result = Invoke-NativeSafe -ExePath $dockerExe -CommandArgs ($composePrefixArgs + $ComposeCmd) -CaptureOutput
    $combinedOutput = @($result.Output)
    foreach ($line in $combinedOutput) {
        $text = [string]$line
        if ($text) {
            Write-Output $text
        }
    }
    if ($result.ExitCode -ne 0) {
        $cmdText = ($composePrefixArgs + $ComposeCmd) -join " "
        $tail = ($combinedOutput | ForEach-Object { [string]$_ } | Where-Object { $_.Trim() } | Select-Object -Last 12) -join [Environment]::NewLine
        if ($tail) {
            throw "$Purpose failed (exit=$($result.ExitCode)): docker $cmdText`n$tail"
        }
        throw "$Purpose failed (exit=$($result.ExitCode)): docker $cmdText"
    }
}

function Assert-ServicesRunningAfterStart {
    param(
        [int]$TimeoutSeconds = 60
    )
    $safeTimeout = [Math]::Max(3, [int]$TimeoutSeconds)
    $deadline = (Get-Date).AddSeconds($safeTimeout)
    $lastExit = 0
    $lastTail = ""
    $lastRunningJoined = "(none)"

    do {
        $result = Invoke-NativeSafe -ExePath $dockerExe -CommandArgs ($composePrefixArgs + @("ps", "--services", "--status", "running")) -CaptureOutput
        $lastExit = $result.ExitCode
        $tail = ($result.Output | ForEach-Object { [string]$_ } | Where-Object { $_.Trim() } | Select-Object -Last 12) -join [Environment]::NewLine
        if ($tail) {
            $lastTail = $tail
        }

        if ($result.ExitCode -eq 0) {
            $runningOutput = @($result.Output)
            $running = @()
            foreach ($line in @($runningOutput)) {
                $name = [string]$line
                if ($name -and $name.Trim()) {
                    $running += $name.Trim()
                }
            }
            $lastRunningJoined = if ($running.Count -gt 0) { $running -join ", " } else { "(none)" }
            if ($running -contains "rag-api") {
                return
            }
        }

        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)

    $cmdText = ($composePrefixArgs + @("ps", "--services", "--status", "running")) -join " "
    if ($lastExit -ne 0) {
        if ($lastTail) {
            throw "Failed to verify running services within ${safeTimeout}s (last exit=$lastExit): docker $cmdText`n$lastTail"
        }
        throw "Failed to verify running services within ${safeTimeout}s (last exit=$lastExit): docker $cmdText"
    }
    throw "Compose start completed but service 'rag-api' is not running within ${safeTimeout}s. Running services: $lastRunningJoined"
}

function Get-ComposeKnownServices {
    $result = Invoke-NativeSafe -ExePath $dockerExe -CommandArgs ($composePrefixArgs + @("ps", "-a", "--services")) -CaptureOutput
    if ($result.ExitCode -ne 0) {
        return @()
    }
    $services = @()
    foreach ($line in @($result.Output)) {
        $name = [string]$line
        if ($name -and $name.Trim()) {
            $services += $name.Trim()
        }
    }
    return $services
}

function Wait-HttpReady {
    param(
        [string]$Url,
        [int]$TimeoutSeconds = 25
    )
    $safeTimeout = [Math]::Max(1, [int]$TimeoutSeconds)
    $deadline = (Get-Date).AddSeconds($safeTimeout)
    do {
        try {
            $resp = Invoke-WebRequest -Uri $Url -Method Get -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
            $status = [int]$resp.StatusCode
            if ($status -ge 200 -and $status -lt 500) {
                return $true
            }
        } catch {
            # Continue waiting.
        }
        Start-Sleep -Milliseconds 800
    } while ((Get-Date) -lt $deadline)
    return $false
}

function Start-ComposeServices {
    param([switch]$Build)

    if ($Build) {
        Invoke-ComposeStrict -ComposeCmd @("up", "-d", "--build") -Purpose "Service start (build)"
        return
    }

    $knownServices = @(Get-ComposeKnownServices)
    $hasRag = $knownServices -contains "rag-api"
    $hasVector = $knownServices -contains "vector-store"

    if ($hasRag -or $hasVector) {
        Write-Output "Detected existing containers. Using fast resume path."
        if ($hasVector) {
            Invoke-ComposeStrict -ComposeCmd @("start", "vector-store") -Purpose "Service fast start (vector-store)"
        }
        if ($hasRag) {
            Invoke-ComposeStrict -ComposeCmd @("start", "rag-api") -Purpose "Service fast start (rag-api)"
        } else {
            Invoke-ComposeStrict -ComposeCmd @("start") -Purpose "Service fast start"
        }
        return
    }

    Invoke-ComposeStrict -ComposeCmd @("up", "-d") -Purpose "Service start"
}

function Show-Status {
    param(
        [string]$NamedTunnelHostname,
        [bool]$NamedMode,
        [string]$ComposeMode,
        [bool]$PublicTunnelEnabled = $true
    )
    Invoke-Compose -ComposeCmd @("ps")
    Write-Output ""
    Write-Output "Compose Mode: $ComposeMode"
    if (-not $PublicTunnelEnabled) {
        Write-Output "Tunnel Mode: disabled"
    } elseif ($NamedMode) {
        Write-Output "Tunnel Mode: named"
    } else {
        Write-Output "Tunnel Mode: quick"
    }
    $url = Get-ExistingTunnelUrl -AllowLogFallback
    if (-not $url -and $NamedTunnelHostname) {
        $url = "https://" + $NamedTunnelHostname.Trim().TrimEnd("/")
    }
    if ($url) {
        Write-Output ""
        Write-Output "Public URL: $url"
    }
}

$dockerExe = Resolve-DockerExe
$dockerDesktopAppExe = Resolve-DockerDesktopApp
$cloudflaredExe = Resolve-CloudflaredExe
$namedTunnelToken = Get-ConfigValue -Name "CF_TUNNEL_TOKEN"
$namedTunnelHostname = Get-ConfigValue -Name "CF_TUNNEL_HOSTNAME"
$quickTunnelWaitSeconds = Get-IntConfigValue -Name "CF_QUICK_TUNNEL_WAIT_SECONDS" -DefaultValue 6 -MinValue 0 -MaxValue 120
$publicTunnelEnabled = Get-BoolConfigValue -Name "ENABLE_PUBLIC_TUNNEL" -DefaultValue $false
$quickTunnelProtocolRaw = Get-ConfigValue -Name "CF_QUICK_TUNNEL_PROTOCOL"
$quickTunnelProtocol = "http2"
if ($quickTunnelProtocolRaw -and $quickTunnelProtocolRaw.Trim()) {
    $candidate = $quickTunnelProtocolRaw.Trim().ToLowerInvariant()
    if ($candidate -in @("http2", "quic", "auto", "default")) {
        $quickTunnelProtocol = $candidate
    } else {
        Write-Warning "Invalid CF_QUICK_TUNNEL_PROTOCOL='$quickTunnelProtocolRaw'. Falling back to http2."
    }
}
$namedMode = [bool]$namedTunnelToken
$composeMode = Resolve-ComposeMode
$composePrefixArgs = Get-ComposePrefixArgs -Mode $composeMode
if ($composeMode -eq "dev" -and -not (Test-Path $composeDevFile)) {
    Write-Warning "Compose mode is dev, but docker-compose.dev.yml was not found. Falling back to base compose."
}

switch ($Action) {
    "start" {
        Write-Output "Starting service..."
        Ensure-DockerReady -DockerExe $dockerExe
        Start-ComposeServices -Build:$Build
        Assert-ServicesRunningAfterStart

        $url = $null
        if ($publicTunnelEnabled) {
            $url = Start-Tunnel `
                -CloudflaredExe $cloudflaredExe `
                -NamedTunnelToken $namedTunnelToken `
                -NamedTunnelHostname $namedTunnelHostname `
                -QuickTunnelWaitSeconds $quickTunnelWaitSeconds `
                -QuickTunnelProtocol $quickTunnelProtocol
        } else {
            Stop-Tunnel
            Write-Output "Public tunnel disabled (set ENABLE_PUBLIC_TUNNEL=true to enable)."
        }
        Show-Status -NamedTunnelHostname $namedTunnelHostname -NamedMode $namedMode -ComposeMode $composeMode -PublicTunnelEnabled $publicTunnelEnabled
        Write-Output ""
        if ($publicTunnelEnabled) {
            if ($url) {
                Write-Output "Access URL: $url"
            } else {
                Write-Warning "No public URL detected yet. Check logs: $tunnelErrLog"
            }
        } else {
            Write-Output "Access URL: local only (http://127.0.0.1:8000/)"
        }
        Write-Output "Service start completed."
    }
    "stop" {
        Stop-Tunnel
        if ($Down) {
            Invoke-ComposeStrict -ComposeCmd @("down") -Purpose "Service down"
        } else {
            Invoke-ComposeStrict -ComposeCmd @("stop") -Purpose "Service stop"
        }
        Write-Output "Service stopped."
    }
    "status" {
        Show-Status -NamedTunnelHostname $namedTunnelHostname -NamedMode $namedMode -ComposeMode $composeMode -PublicTunnelEnabled $publicTunnelEnabled
    }
}

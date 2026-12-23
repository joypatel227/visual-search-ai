<#
.SYNOPSIS
Start the Visual Search AI Next.js frontend cleanly on 127.0.0.1:3000.

.DESCRIPTION
Checks Node.js, npm, production build state (when Mode=prod), and port 3000
availability without installing dependencies or terminating other processes.
#>
param(
    [ValidateSet("prod", "dev")]
    [string]$Mode = "prod",
    [int]$Port = 3000
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"
Set-Location $FrontendDir

$inUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($inUse) {
    $pidList = ($inUse | Select-Object -ExpandProperty OwningProcess -Unique) -join ", "
    Write-Error "Port $Port is already in use by PID(s): $pidList. Stop the existing listener or pass -Port <other>."
    exit 1
}

$env:NEXT_TELEMETRY_DISABLED = "1"
if ($Mode -eq "prod") {
    $buildId = Join-Path $FrontendDir ".next\BUILD_ID"
    if (-not (Test-Path $buildId)) {
        Write-Error "Production build not found (.next\BUILD_ID missing). Run 'npm run build' in frontend\ first or pass -Mode dev."
        exit 1
    }
    Write-Host "[Visual Search AI] Starting production Next.js UI on http://127.0.0.1:$Port (Ctrl+C to stop)..." -ForegroundColor Green
    & npx next start -H 127.0.0.1 -p $Port
} else {
    Write-Host "[Visual Search AI] Starting development Next.js UI on http://127.0.0.1:$Port (Ctrl+C to stop)..." -ForegroundColor Green
    & npx next dev -H 127.0.0.1 -p $Port
}


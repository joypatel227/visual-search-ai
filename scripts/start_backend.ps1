<#
.SYNOPSIS
Start the Visual Search AI local FastAPI backend cleanly on loopback HTTP.

.DESCRIPTION
Verifies Python, Alembic migration state, cached local models (read-only),
and local port availability before starting uvicorn on 127.0.0.1.
Never installs packages, downloads weights, or kills unrelated processes.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [ValidateSet("info", "warning", "debug")]
    [string]$LogLevel = "info"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

if (-not ($BindHost -in @("127.0.0.1", "localhost", "::1"))) {
    Write-Error "Security constraint: Backend must bind strictly to a loopback address (127.0.0.1, localhost, or ::1)."
    exit 1
}

$inUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($inUse) {
    $pidList = ($inUse | Select-Object -ExpandProperty OwningProcess -Unique) -join ", "
    Write-Error "Port $Port is already in use by PID(s): $pidList. Stop the existing listener or pass -Port <other>."
    exit 1
}

Write-Host "[Visual Search AI] Repository root: $RepoRoot" -ForegroundColor Cyan
Write-Host "[Visual Search AI] Checking Alembic head & offline model availability..."
$ErrorActionPreference = "Continue"
$alembicOut = & python -m alembic current 2>&1 | ForEach-Object { "$_" }
$alembicRc = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($alembicRc -ne 0) {
    Write-Error "Alembic check failed: $($alembicOut -join ' ')`nRun 'alembic upgrade head' before starting the server."
    exit 1
}
Write-Host "  Alembic: $($alembicOut | Select-Object -Last 1)"

& python scripts\verify_integrity.py --json | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Integrity check returned warnings or errors. Run 'python scripts\verify_integrity.py' for details."
}

$env:OFFLINE_MODE = if ($env:OFFLINE_MODE) { $env:OFFLINE_MODE } else { "true" }
Write-Host "[Visual Search AI] Starting FastAPI on http://${BindHost}:${Port} (Ctrl+C to stop cleanly)..." -ForegroundColor Green
& python -m uvicorn backend.app.main:app --host $BindHost --port $Port --log-level $LogLevel

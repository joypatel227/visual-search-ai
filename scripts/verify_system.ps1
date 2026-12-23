<#
.SYNOPSIS
Run a non-destructive health, environment, integrity, and model availability check.
#>
param(
    [string]$BackendUrl = "http://127.0.0.1:8000"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== Visual Search AI Local Environment & Integrity Verification ===" -ForegroundColor Cyan
$ErrorActionPreference = "Continue"
$pyVer = (& python --version 2>&1) -join " "
$nodeVer = (& node -v 2>&1) -join " "
$npmVer = (& npm -v 2>&1) -join " "
$ffVer = ((& ffmpeg -version 2>&1) | Select-Object -First 1)
$alembicCur = ((& python -m alembic current 2>&1) | Select-Object -Last 1)
$ErrorActionPreference = "Stop"
Write-Host "Python:  $pyVer"
Write-Host "Node:    $nodeVer"
Write-Host "npm:     $npmVer"
Write-Host "FFmpeg:  $ffVer"
Write-Host "Alembic: $alembicCur"

Write-Host "`n--- Storage, SQLite & Model Integrity ---" -ForegroundColor Cyan
& python scripts\verify_integrity.py
if ($LASTEXITCODE -ne 0) {
    Write-Error "Integrity audit reported errors."
    exit 1
}

Write-Host "`n--- Live Backend Endpoint Probe ($BackendUrl) ---" -ForegroundColor Cyan
try {
    $live = Invoke-RestMethod -Uri "$BackendUrl/health/live" -TimeoutSec 3
    $ready = Invoke-RestMethod -Uri "$BackendUrl/health/ready" -TimeoutSec 3
    $caps = Invoke-RestMethod -Uri "$BackendUrl/v1/search/capabilities" -TimeoutSec 3
    Write-Host "Live:    $($live.data.status) | Ready: $($ready.data.status)" -ForegroundColor Green
    Write-Host "Vector:  $($caps.data.vector_backend_active) (FAISS available=$($caps.data.faiss_available))"
    Write-Host "Lexical: $($caps.data.lexical_backend_active)"
} catch {
    Write-Host "Backend not currently listening at $BackendUrl (start via .\scripts\start_backend.ps1 to test HTTP endpoints)." -ForegroundColor Yellow
}

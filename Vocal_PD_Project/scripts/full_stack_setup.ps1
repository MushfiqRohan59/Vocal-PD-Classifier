# scripts/full_stack_setup.ps1
# =============================================================================
#  Vocal-PD-Classifier — Windows PowerShell Setup Script
# =============================================================================

param (
    [string]$Mode = "Docker"
)

$ErrorActionPreference = "Stop"

# Set Project Directory
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectDir = Split-Path -Parent $ScriptDir
Set-Location $ProjectDir

Write-Host ""
Write-Host "--- VOCAL-PD SETUP SCRIPT ---" -ForegroundColor Cyan
Write-Host "[INFO] Project: $ProjectDir" -ForegroundColor Blue

# 1. Create Data Directories
Write-Host "[INFO] Checking directories..." -ForegroundColor Blue
$Dirs = @(
    "data\audio\HC_AH", "data\audio\PD_AH", "data\metadata",
    "data\processed\pipeline2", "outputs\classic\unified",
    "outputs\novel\runs", "outputs\reports"
)

foreach ($Dir in $Dirs) {
    $Path = Join-Path $ProjectDir $Dir
    if (-not (Test-Path $Path)) {
        New-Item -ItemType Directory -Force -Path $Path | Out-Null
    }
}

# 2. Docker Mode
if ($Mode -eq "Docker") {
    Write-Host "[INFO] Starting App services..." -ForegroundColor Blue
    # MLflow removed! Just starting the core app.
    docker compose up --build -d fastapi frontend

    Write-Host ""
    Write-Host "Services are running:" -ForegroundColor Green
    Write-Host "Frontend -> http://localhost:3000"
    Write-Host "FastAPI  -> http://localhost:8000/docs"
    Write-Host ""
} else {
    Write-Host "Local mode selected. Run manually." -ForegroundColor Yellow
}

Write-Host "[OK] Setup script finished."
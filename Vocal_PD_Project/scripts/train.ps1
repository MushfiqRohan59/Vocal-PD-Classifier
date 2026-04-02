# scripts/train.ps1
# =============================================================================
#  Vocal-PD-Classifier — Windows Training Script
# =============================================================================

$ErrorActionPreference = "Stop"

# Get project root directory
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectDir = Split-Path -Parent $ScriptDir

Set-Location $ProjectDir

Write-Host ""
Write-Host "  [VOCAL-PD TRAINING RUNNER]" -ForegroundColor Cyan
Write-Host ""

# 1. Verify Virtual Environment
$VenvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[ERROR] .venv\Scripts\python.exe not found!" -ForegroundColor Red
    exit 1
}

# 2. Pipeline 1
Write-Host "[INFO] Starting Pipeline 1..." -ForegroundColor Blue
try {
    & $VenvPython "scripts\run_pipeline_1.py"
    Write-Host "[OK] Pipeline 1 Success." -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Pipeline 1 Failed." -ForegroundColor Red
    exit 1
}

# 3. Pipeline 2
Write-Host "[INFO] Starting Pipeline 2..." -ForegroundColor Blue
try {
    & $VenvPython "scripts\run_pipeline_2.py"
    Write-Host "[OK] Pipeline 2 Success." -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Pipeline 2 Failed." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Done! Models are in the outputs/ directory."
Write-Host "Run .\scripts\setup.ps1 to start the App."
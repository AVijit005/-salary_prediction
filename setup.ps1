# PowerShell Setup & Execution Script for ABC Technologies - Salary Prediction System

Write-Host "======================================" -ForegroundColor Cyan
Write-Host " ABC Technologies - Salary Prediction" -ForegroundColor Cyan
Write-Host " Environment Setup & Activation" -ForegroundColor Cyan
Write-Host "======================================" -ForegroundColor Cyan

# 1. Create venv if missing
if (-not (Test-Path -Path "venv")) {
    Write-Host "`n[1/4] Creating virtual environment (venv)..." -ForegroundColor Yellow
    python -m venv venv
}

# 2. Activate virtual environment in current PowerShell session
Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Yellow
$env:PATH = "$PSScriptRoot\venv\Scripts;$env:PATH"

# 3. Install requirements
Write-Host "[3/4] Checking required libraries..." -ForegroundColor Yellow
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Prepare data
Write-Host "[4/4] Preparing dataset (adding Age and Gender)..." -ForegroundColor Yellow
.\venv\Scripts\python.exe prepare_data.py

Write-Host "`n======================================" -ForegroundColor Green
Write-Host " Setup & Activation Complete!" -ForegroundColor Green
Write-Host " You can now run:" -ForegroundColor White
Write-Host "   python train_model.py" -ForegroundColor Yellow
Write-Host "   streamlit run app.py" -ForegroundColor Yellow
Write-Host "======================================" -ForegroundColor Green

@echo off
echo ======================================
echo  ABC Technologies - Salary Prediction
echo  Environment Setup (Windows CMD & PowerShell)
echo ======================================

echo.
echo [1/4] Creating virtual environment (venv)...
if not exist venv (
    python -m venv venv
)

echo [2/4] Activating virtual environment...
set PATH=%~dp0venv\Scripts;%PATH%
call venv\Scripts\activate.bat

echo [3/4] Installing required libraries...
python -m pip install -r requirements.txt

echo [4/4] Preparing dataset (adding Age and Gender)...
python prepare_data.py

echo.
echo ======================================
echo  Setup Complete!
echo.
echo  To run the ML Pipeline:
echo    python train_model.py
echo.
echo  To run the Streamlit App:
echo    .\venv\Scripts\python.exe -m streamlit run app.py
echo ======================================

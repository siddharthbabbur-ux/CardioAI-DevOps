@echo off
setlocal
cd /d "%~dp0"
title CardioAI Launcher

echo.
echo ==========================================
echo          CARDIOAI - PROJECT SETUP
echo ==========================================
echo.

where py >nul 2>nul
if %errorlevel%==0 (
    set "PYTHON=py -3.12"
    %PYTHON% --version >nul 2>nul
    if errorlevel 1 set "PYTHON=py -3"
) else (
    set "PYTHON=python"
)

%PYTHON% --version
if errorlevel 1 (
    echo Python was not found. Install Python 3.10-3.12 and select "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating virtual environment...
    %PYTHON% -m venv .venv
    if errorlevel 1 goto failed
)

echo [2/4] Installing required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

if not exist "models\heart_disease_pipeline.joblib" (
    echo [3/4] Training the ML model. Internet is required for the first run...
    ".venv\Scripts\python.exe" train_model.py
    if errorlevel 1 (
        echo.
        echo Model training failed. Check your internet connection and try again.
        echo You can also place processed.cleveland.data inside the data folder.
        pause
        exit /b 1
    )
) else (
    echo [3/4] Existing trained model found. Skipping training.
)

echo [4/4] Starting CardioAI...
echo Open http://127.0.0.1:5000 in your browser.
echo Keep this window open while using the application.
echo Press CTRL+C to stop the server.
echo.
start "" http://127.0.0.1:5000
".venv\Scripts\python.exe" app.py
pause
exit /b 0

:failed
echo.
echo Setup failed. Read the error above, then retry.
pause
exit /b 1

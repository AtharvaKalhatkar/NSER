@echo off
set PYTHONUTF8=1
title Noise-Robust SER Web Dashboard (Group 14)
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo =================================================================
    echo  ERROR: Virtual environment (.venv) not found!
    echo  Please double-click setup_gpu_pc.bat FIRST (one-time setup).
    echo =================================================================
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

echo =================================================================
echo  Starting Noise-Robust Speech Emotion Recognition Dashboard...
echo  Browser will open automatically once the model finishes loading.
echo  Keep this window open while using the dashboard!
echo =================================================================
python src\web_dashboard.py --open
pause

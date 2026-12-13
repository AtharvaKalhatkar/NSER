@echo off
set PYTHONUTF8=1
title Noise-Robust SER Setup (Windows RTX 4050)
cd /d "%~dp0"

echo =================================================================
echo  Noise-Robust SER - One-Click Setup for Windows 11 (RTX 4050)
echo =================================================================

if not exist ".venv" (
    echo [1/4] Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python not found! Install Python 3.10-3.12 from python.org and check "Add Python to PATH".
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat

echo [2/4] Upgrading pip ...
python -m pip install --upgrade pip

echo [3/4] Installing PyTorch with CUDA 12.4 for RTX 4050 GPU ...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo [4/4] Installing project libraries ...
pip install -r requirements.txt

echo.
echo Verifying NVIDIA RTX 4050 detection:
python -c "import torch; print('  PyTorch:', torch.__version__); print('  CUDA Available:', torch.cuda.is_available()); print('  Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo.
echo =================================================================
echo  SETUP COMPLETE!
echo  Double-click run_demo.bat to open http://localhost:8080
echo =================================================================
pause

@echo off
set PYTHONUTF8=1
title Noise-Robust SER - RTX 4050 GPU Training & Evaluation
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo Virtual environment not found! Run setup_gpu_pc.bat first.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

echo =================================================================
echo  [1/4] Checking Dataset (Downloads RAVDESS ~208 MB if missing)...
echo =================================================================
python src\setup_dataset.py
if errorlevel 1 (
    echo ERROR setting up dataset! You can also run: python src\setup_dataset.py --zip PATH_TO_ZIP
    pause
    exit /b 1
)

echo.
echo =================================================================
echo  [2/4] Checking NVIDIA RTX 4050 GPU...
echo =================================================================
python -c "import torch; print('  CUDA Available:', torch.cuda.is_available()); print('  Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (Fallback)')"

echo.
echo =================================================================
echo  [3/4] Building Cache & Training Hybrid CNN-BiLSTM (25 Epochs, Batch 64)...
echo =================================================================
python src\train.py --epochs 25 --patience 8 --batch-size 64
if errorlevel 1 (
    echo ERROR during training!
    pause
    exit /b 1
)

echo.
echo =================================================================
echo  [4/4] Running Full Multi-Condition Evaluation & Generating Charts...
echo =================================================================
python src\evaluate.py

echo.
echo =================================================================
echo  ALL DONE! Double-click run_demo.bat to view Results & Live Demo!
echo =================================================================
pause

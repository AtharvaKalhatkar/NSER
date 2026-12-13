#!/usr/bin/env bash
# One-Click Dataset Download + GPU Training + Evaluation (Linux RTX 4050)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="python3"
if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
fi

echo "================================================================="
echo " [1/4] Checking Dataset (Downloads RAVDESS ~208 MB if missing)..."
echo "================================================================="
"$PYTHON_BIN" src/setup_dataset.py

echo ""
echo "================================================================="
echo " [2/4] Checking GPU Device..."
echo "================================================================="
"$PYTHON_BIN" -c "import torch; print('  CUDA Available:', torch.cuda.is_available()); print('  Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo ""
echo "================================================================="
echo " [3/4] Building Cache & Training Hybrid CNN-BiLSTM (25 Epochs, Batch 64)..."
echo "================================================================="
"$PYTHON_BIN" src/train.py --epochs 25 --patience 8 --batch-size 64

echo ""
echo "================================================================="
echo " [4/4] Running Multi-SNR Evaluation & Generating Plots..."
echo "================================================================="
"$PYTHON_BIN" src/evaluate.py

echo ""
echo "================================================================="
echo " ALL DONE! Run ./run_demo.sh to view dashboard at http://localhost:8080"
echo "================================================================="

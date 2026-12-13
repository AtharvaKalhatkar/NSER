#!/usr/bin/env bash
# One-Click Setup for RTX 4050 / GPU PC (Linux / Ubuntu)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "================================================================="
echo " Noise-Robust SER - Setup for RTX 4050 GPU PC (Linux)"
echo "================================================================="

if [ ! -d ".venv" ]; then
    echo "[1/4] Creating Python virtual environment (.venv)..."
    python3 -m venv .venv
fi

source .venv/bin/activate
echo "[2/4] Upgrading pip..."
python -m pip install --upgrade pip -q

echo "[3/4] Installing PyTorch with CUDA 12.4 GPU support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo "[4/4] Installing audio & ML dependencies..."
pip install -r requirements.txt

echo ""
echo "Verifying GPU detection:"
python -c "import torch; print('  PyTorch:', torch.__version__); print('  CUDA Available:', torch.cuda.is_available()); print('  Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
echo ""
echo "================================================================="
echo " SETUP COMPLETE!"
echo " Run dashboard:   source .venv/bin/activate && python src/web_dashboard.py"
echo " Run GPU training: source .venv/bin/activate && python src/train.py --epochs 25"
echo " Run evaluation:  source .venv/bin/activate && python src/evaluate.py"
echo "================================================================="

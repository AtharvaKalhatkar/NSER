#!/usr/bin/env bash
# Quick Launch Script for Noise-Robust SER Web Dashboard
# Final Year Project - Group 14

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="python3"
if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
fi

echo "================================================================="
echo " Starting Noise-Robust Speech Emotion Recognition Dashboard..."
echo " Group 14 | Final Year Project"
echo "================================================================="

"$PYTHON_BIN" src/web_dashboard.py

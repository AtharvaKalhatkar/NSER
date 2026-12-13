"""
Central Configuration for Noise-Robust Speech Emotion Recognition (SER) System.
All parameters strictly match Review 2 System Architecture and Research Specifications.
Optimized for smooth, lightweight execution on consumer PC (8 GB RAM / Multi-core CPU).
"""

import os
import sys
from pathlib import Path
import torch

# Ensure UTF-8 console output on Windows CMD/PowerShell so emoji/status icons never crash
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Base Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "ravdess"
NOISE_DATA_DIR = DATA_DIR / "noise"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

for d in [DATA_DIR, NOISE_DATA_DIR, PROCESSED_DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Hardware & System Safety Controls
CPU_NUM_THREADS = 4
torch.set_num_threads(CPU_NUM_THREADS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Audio Preprocessing Parameters
SAMPLE_RATE = 16000          # Standard 16 kHz mono sampling
CLIP_DURATION = 3.0          # Fixed 3.0-second duration
TARGET_SAMPLES = int(SAMPLE_RATE * CLIP_DURATION) # 48,000 samples
TOP_DB_TRIM = 30             # Energy-based silence trimming threshold

# Time-Frequency Feature Extraction (Log-Mel Spectrogram)
N_MELS = 128                 # 128 Mel filterbanks
N_FFT = 512                  # STFT window width
WIN_LENGTH = 400             # 25 ms Hamming window (400 samples at 16 kHz)
HOP_LENGTH = 160             # 10 ms hop size (160 samples at 16 kHz)
F_MIN = 50.0                 # Lower bound frequency
F_MAX = 8000.0               # Upper bound Nyquist frequency
# Expected Spectrogram Shape: (1, 128, 251) where 251 is time frames (1 + 40000 // 160)

# Dynamic Noise Augmentation Settings
ENABLE_DYNAMIC_NOISE = True
AUGMENT_PROBABILITY = 0.70   # 70% chance of noise injection during training
SNR_MIN = 0.0                # Minimum Signal-to-Noise Ratio (heavy noise)
SNR_MAX = 20.0               # Maximum Signal-to-Noise Ratio (light noise)

# Target Emotion Classes (8 classes of RAVDESS)
EMOTION_LABELS = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise"
]
NUM_CLASSES = len(EMOTION_LABELS)

RAVDESS_CODE_TO_EMOTION = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise"
}

LABEL_TO_ID = {label: i for i, label in enumerate(EMOTION_LABELS)}
ID_TO_LABEL = {i: label for i, label in enumerate(EMOTION_LABELS)}

# Model Architecture Parameters (Hybrid 2D CNN-BiLSTM)
CNN_CHANNELS = [32, 64, 128, 256] # 4 cascaded Local Feature Learning Blocks (LFLBs)
LSTM_HIDDEN_SIZE = 256             # 256 units per direction in BiLSTM
LSTM_NUM_LAYERS = 1
DROPOUT_RATE = 0.30

# Training Hyperparameters (auto-scales batch size when NVIDIA CUDA GPU is available)
BATCH_SIZE = 64 if torch.cuda.is_available() else 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 2e-4
MAX_EPOCHS = 25 if torch.cuda.is_available() else 16
PATIENCE = 7                 # Early stopping patience
NUM_WORKERS = 0              # In-process mmap loading prevents worker RAM bloat & swap thrashing

# Speaker-Disjoint Evaluation Protocol (LOSO)
# In RAVDESS: Actors 1-20 for Train/Val (disjoint), Actors 21-24 for strict Unseen Test
TRAIN_VAL_ACTORS = list(range(1, 21))
TEST_ACTORS = [21, 22, 23, 24]  # 2 Male (21, 23), 2 Female (22, 24)

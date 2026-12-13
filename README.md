# A Hybrid Deep Learning Approach for Noise-Robust Speech Emotion Recognition (SER)

**B.E. Final Year Project (2026–27) | Group 14**  
*Department of Information Technology, JSPM's Bhivarabai Sawant Institute of Technology & Research (BSIOTR), Wagholi, Pune*  
**Guided By:** Prof. Rekha Kotwal  
**Team Members:** Atharva Kalhatkar · Pavan Duttargi · Samrat Jadhav · Vedesh Gavali  

🔗 **Live Project Showcase (GitHub Pages):** [https://atharvakalhatkar.github.io/NSER/](https://atharvakalhatkar.github.io/NSER/)

---

## 📌 Executive Overview

Speech Emotion Recognition (SER) systems trained exclusively on studio-clean recordings suffer catastrophic accuracy drops under real-world traffic, crowd babble, or stationary noise, while aggressive front-end denoisers strip subtle prosodic and harmonic micro-tremors needed to separate emotions.

This repository provides a complete, end-to-end **Noise-Robust SER System** engineered to keep emotion predictions invariant across **$0\text{ dB}$ to $20\text{ dB}$ SNR** without relying on destructive front-end enhancement:

1. **Balanced Multi-Condition Noise Engine (`src/noise_augmentation.py`, `src/build_mct_cache.py`):** Calibrated SNR mixing across **Clean ($\infty$ dB)**, **20 dB**, **10 dB**, and **0 dB** spanning **White Gaussian**, **Pink ($1/f$)**, **Vehicular Traffic**, and **Multi-Talker Babble** soundscapes.
2. **CMVN Time-Frequency Frontend (`src/feature_extraction.py`):** 16 kHz mono standardization (3.0 s / 48,000 samples), 30 dB energy silence trimming, and 128-band Log-Mel spectrograms (25 ms Hamming window, 10 ms hop) normalized via per-frequency-band **CMVN**.
3. **Lightweight Hybrid 2D CNN-BiLSTM (`src/model.py` — `931,976` Parameters):**
   - **4 Cascaded Local Feature Learning Blocks (LFLBs):** Conv2D ($3\times 3$) → BatchNorm2D → ELU → MaxPool2D ($2\times 2$) + Spatial Dropout.
   - **$1\times 1$ Bottleneck Projection:** Compresses channels ($128 \rightarrow 64$) for low-latency CPU inference.
   - **Bidirectional LSTM + Temporal Global Average Pooling:** 128 hidden units per direction (256 bidirectional states) + Dense (96 units, ELU, 30% Dropout) + 8-Class Softmax.
4. **Strict Speaker-Disjoint LOSO Protocol (`src/dataset.py`):**
   - **Train:** Actors 01–16 (3,840 multi-condition spectrograms)
   - **Validation:** Actors 17–20 (960 unseen spectrograms)
   - **Blind Test:** Actors 21–24 (960 unseen spectrograms)
   - Zero-copy memory-mapped (`mmap`) `.npy` streaming prevents swap thrashing and keeps training RAM lightweight.

---

## 📊 Experimental Results (Unseen Blind Test Actors 21–24, N = 960)

### 1. Cross-SNR Robustness & Prediction Consistency
| Acoustic Condition | Samples | Accuracy (%) | Macro F1 (%) | Weighted F1 (%) | Consistency vs Clean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean ($\infty$ dB)** | 240 | **58.33%** | 55.87% | 57.24% | **100.00%** (Reference) |
| **20 dB SNR** | 240 | **57.50%** | 55.29% | 56.31% | **85.42%** |
| **10 dB SNR** | 240 | **57.08%** | 55.34% | 56.51% | **78.75%** |
| **0 dB SNR** | 240 | **58.33%** | 55.90% | 57.06% | **70.00%** |
| **Overall Blind Test** | **960** | **57.81%** | **55.63%** | **56.82%** | *(8-Class Chance: 12.50%)* |

### 2. Accuracy by Noise Soundscape (0–20 dB SNR, 180 clips each)
- **Vehicular Traffic:** **61.67%** accuracy (`59.82%` Macro F1)
- **White Gaussian:** **57.22%** accuracy (`54.87%` Macro F1)
- **Pink ($1/f$):** **56.11%** accuracy (`54.09%` Macro F1)
- **Multi-Talker Babble:** **55.56%** accuracy (`52.69%` Macro F1)

### 3. Edge Deployment & Dynamic INT8 Quantization Benchmark
| Variant | Model Footprint | CPU Inference Latency | Blind Test Accuracy |
| :--- | :---: | :---: | :---: |
| **Hybrid CNN-BiLSTM (FP32)** | 3.57 MB | **16.28 ms** | 57.81% |
| **Hybrid CNN-BiLSTM (Dynamic INT8)** | **1.63 MB** *(-54%)* | **16.94 ms** | **58.54%** |

*(Both variants meet the `<50 ms` real-time CPU latency constraint on consumer hardware.)*

---

## 📈 Visual Evaluation Gallery

| Training & Validation Curves | Multi-Condition SNR Robustness |
| :---: | :---: |
| ![Training Curves](outputs/training_validation_curves.png) | ![SNR Robustness](outputs/snr_robustness_comparison.png) |

| 8-Class Confusion Matrix (Actors 21–24) | Per-Emotion Precision, Recall & F1 |
| :---: | :---: |
| ![Confusion Matrix](outputs/confusion_matrix.png) | ![Per-Class F1](outputs/per_class_f1_chart.png) |

---

## 🚀 Quick Start: Clone, Train on GPU & Run Live Web Demo

> **Note:** The raw RAVDESS dataset (~208.5 MB download) and generated mmap tensor cache (~887 MB) are excluded from Git via `.gitignore` and are **automatically fetched and built** on your machine when you run `train_and_eval_gpu`. Pre-trained weights (`checkpoints/best_hybrid_ser_model.pth`, 3.57 MB) are included so you can also launch the demo immediately!

### Windows 10 / 11 (e.g., NVIDIA RTX 4050 GPU PC)
Requires **Python 3.10–3.12** with *"Add Python to PATH"* enabled.

```bat
git clone https://github.com/AtharvaKalhatkar/NSER.git
cd NSER

:: 1. One-time setup: creates .venv & installs PyTorch CUDA 12.4 + dependencies
setup_gpu_pc.bat

:: 2. Downloads RAVDESS, builds 5,760-sample cache, trains 25 epochs on GPU & evaluates
train_and_eval_gpu.bat

:: 3. Launch Interactive Web Dashboard at http://localhost:8080
run_demo.bat
```

### Linux / Ubuntu (RTX GPU or CPU)
```bash
git clone https://github.com/AtharvaKalhatkar/NSER.git
cd NSER
chmod +x setup_gpu_pc.sh train_and_eval_gpu.sh run_demo.sh

./setup_gpu_pc.sh
./train_and_eval_gpu.sh
./run_demo.sh
```

### Manual Training / CLI Inference
```bash
# Custom training run
python src/train.py --epochs 35 --patience 10 --batch-size 64 --max-lr 0.0015

# Full blind-speaker evaluation & chart regeneration
python src/evaluate.py

# Single-clip noisy test from CLI
python src/demo_predict.py --audio "data/raw/ravdess/Actor_21/03-01-05-01-01-01-21.wav" --noise --snr 10 --noise-type babble
```

---

## 📂 Repository Structure

```text
NSER/
├── checkpoints/best_hybrid_ser_model.pth   # Saved FP32 model checkpoint (3.57 MB)
├── docs/                                   # Static GitHub Pages showcase site
├── outputs/                                # Evaluation plots, classification report & JSON metrics
├── src/
│   ├── build_mct_cache.py                  # Multi-condition (Clean/20/10/0 dB) mmap cache builder
│   ├── config.py                           # Audio DSP, CNN-BiLSTM & training hyperparameters
│   ├── dataset.py                          # Speaker-disjoint LOSO DataLoader + SpecAugment
│   ├── demo_predict.py                     # CLI Clean-vs-Noisy prediction tool
│   ├── evaluate.py                         # Cross-SNR, soundscape & INT8 benchmark suite
│   ├── feature_extraction.py               # 16 kHz trim + 128-band CMVN Log-Mel extraction
│   ├── model.py                            # Hybrid 2D CNN-BiLSTM network (931,976 params)
│   ├── noise_augmentation.py               # Deterministic SNR mixer & loudness normalizer
│   ├── setup_dataset.py                    # Automatic Zenodo RAVDESS downloader & organizer
│   ├── train.py                            # AdamW + OneCycleLR trainer with live JSON progress
│   └── web_dashboard.py                    # Interactive HTML5 Web UI (Live Demo, Results/PDF, Train)
├── setup_gpu_pc.bat / .sh                  # One-click CUDA 12.4 venv setup
├── train_and_eval_gpu.bat / .sh            # One-click dataset fetch + GPU training + evaluation
├── run_demo.bat / .sh                      # Launch Web Dashboard on http://localhost:8080
└── requirements.txt
```

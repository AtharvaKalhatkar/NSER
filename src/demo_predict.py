"""
Real-Time Inference & Single-Clip Emotion Predictor.
Takes any audio file (.wav, .mp3, .flac), extracts 128-band CMVN Log-Mel Spectrogram,
runs the trained Hybrid CNN-BiLSTM model, and returns/displays:
  - Top Predicted Emotion Label & Confidence Percentage (%)
  - Full Emotion Probability Distribution
  - Single-clip & Multi-SNR Robustness Comparison (Clean, 20 dB, 10 dB, 0 dB)
  - Measured End-to-End Inference Latency (<50 ms neural inference target)
"""

import argparse
import sys
import time
import zlib
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from src import config
from src.feature_extraction import (
    load_and_preprocess_audio,
    extract_logmel_spectrogram,
)
from src.model import HybridCNNBiLSTM
from src.noise_augmentation import NOISE_TYPE_NAMES


def deterministic_clip_seed(audio_name: str, snr_db: float, noise_type: str | int = None) -> int:
    nt_part = str(noise_type) if noise_type is not None else "auto"
    key = f"{audio_name}:{snr_db:.2f}:{nt_part}".encode("utf-8")
    return zlib.crc32(key) & 0x7FFFFFFF


def load_inference_model(checkpoint_path: Path = None):
    if checkpoint_path is None:
        checkpoint_path = config.CHECKPOINT_DIR / "best_hybrid_ser_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at: {checkpoint_path}.\n"
            "Please train the model first by running `python3 src/train.py`."
        )

    model = HybridCNNBiLSTM().to(config.DEVICE)
    ckpt = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def predict_emotion_from_audio(
    audio_path: str | Path,
    model: HybridCNNBiLSTM = None,
    add_noise: bool = False,
    snr_db: float = 15.0,
    noise_type: str | int = None,
) -> dict:
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if model is None:
        model = load_inference_model()

    # 1. Preprocessing & Feature Extraction
    t0 = time.time()
    seed = deterministic_clip_seed(audio_path.name, snr_db, noise_type) if add_noise else None
    resolved_noise_type = noise_type
    if add_noise and (resolved_noise_type is None or resolved_noise_type == "auto"):
        # Deterministically pick one of 4 soundscapes based on file+SNR so playback & predict match
        resolved_noise_type = NOISE_TYPE_NAMES[seed % len(NOISE_TYPE_NAMES)]

    audio, actual_snr = load_and_preprocess_audio(
        audio_path,
        augment=add_noise,
        snr_db=snr_db,
        noise_type_idx=resolved_noise_type if add_noise else None,
        seed=seed,
    )
    spec = extract_logmel_spectrogram(audio)
    tensor = torch.from_numpy(spec).unsqueeze(0).to(config.DEVICE)
    t_prep = (time.time() - t0) * 1000.0

    # 2. Neural Forward Pass
    t1 = time.time()
    logits = model(tensor)
    probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    t_infer = (time.time() - t1) * 1000.0

    t_total = t_prep + t_infer
    pred_id = int(np.argmax(probs))
    pred_label = config.ID_TO_LABEL[pred_id]
    confidence = float(probs[pred_id]) * 100.0

    prob_dict = {
        config.ID_TO_LABEL[i]: float(probs[i]) * 100.0
        for i in range(config.NUM_CLASSES)
    }

    return {
        "file_name": audio_path.name,
        "predicted_emotion": pred_label,
        "confidence": confidence,
        "probabilities": prob_dict,
        "noise_added": add_noise,
        "noise_type": str(resolved_noise_type) if add_noise else "clean",
        "snr_db": actual_snr if add_noise else None,
        "latency_breakdown": {
            "feature_extraction_ms": round(t_prep, 2),
            "model_inference_ms": round(t_infer, 2),
            "total_latency_ms": round(t_total, 2),
        },
    }


@torch.inference_mode()
def compare_all_noise_conditions(
    audio_path: str | Path,
    model: HybridCNNBiLSTM = None,
    noise_type: str | int = None,
) -> dict:
    """Runs Clean, 20 dB, 10 dB, and 0 dB inference on the same clip and checks consistency."""
    if model is None:
        model = load_inference_model()

    conditions = [
        ("clean", False, 999.0),
        ("20", True, 20.0),
        ("10", True, 10.0),
        ("0", True, 0.0),
    ]
    results = []
    for key, add_n, snr in conditions:
        res = predict_emotion_from_audio(
            audio_path, model=model, add_noise=add_n, snr_db=snr, noise_type=noise_type
        )
        res["condition_key"] = key
        results.append(res)

    clean_emo = results[0]["predicted_emotion"]
    noisy_matches = sum(1 for r in results[1:] if r["predicted_emotion"] == clean_emo)
    return {
        "file_name": Path(audio_path).name,
        "clean_emotion": clean_emo,
        "consistency_matches": noisy_matches,
        "consistency_total": len(results) - 1,
        "consistency_pct": round(100.0 * noisy_matches / max(len(results) - 1, 1), 1),
        "conditions": results,
    }


def print_prediction_results(res: dict):
    print("=" * 60)
    print(" SPEECH EMOTION RECOGNITION (SER) - INFERENCE REPORT")
    print("=" * 60)
    print(f"File Tested:       {res['file_name']}")
    if res["noise_added"]:
        print(f"Noise Condition:   {res['noise_type'].title()} Noise ({res['snr_db']:.1f} dB SNR)")
    else:
        print("Noise Condition:   Clean Input Audio")
    print(f"Predicted Emotion: {res['predicted_emotion'].upper()}")
    print(f"Model Confidence:  {res['confidence']:.2f}%")
    print("-" * 60)
    print("Probability Distribution:")
    for emo, prob in sorted(res["probabilities"].items(), key=lambda x: x[1], reverse=True):
        bar_len = int(prob / 2.5)
        bar = "█" * bar_len + "░" * (40 - bar_len)
        print(f"  {emo:<10} [{bar}] {prob:5.2f}%")
    print("-" * 60)
    print("Latency Performance Breakdown:")
    print(f"  • Feature Extraction: {res['latency_breakdown']['feature_extraction_ms']} ms")
    print(f"  • Hybrid CNN-BiLSTM:  {res['latency_breakdown']['model_inference_ms']} ms")
    print(f"  • Total End-to-End:   {res['latency_breakdown']['total_latency_ms']} ms")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Single-clip Speech Emotion Predictor")
    parser.add_argument("--audio", type=str, default=None, help="Path to WAV/FLAC audio clip")
    parser.add_argument("--noise", action="store_true", help="Inject dynamic background noise")
    parser.add_argument("--snr", type=float, default=10.0, help="Target SNR in dB (0 to 20)")
    parser.add_argument("--noise-type", type=str, default="auto", help="white | pink | traffic | babble | auto")
    args = parser.parse_args()

    if args.audio:
        sample = Path(args.audio)
    else:
        test_files = sorted(list(config.RAW_DATA_DIR.glob("Actor_21/*.wav")))
        if not test_files:
            test_files = sorted(list(config.RAW_DATA_DIR.glob("**/*.wav")))
        if not test_files:
            print("No audio files found for testing.")
            sys.exit(1)
        sample = test_files[0]

    res = predict_emotion_from_audio(
        sample,
        add_noise=args.noise,
        snr_db=args.snr,
        noise_type=args.noise_type,
    )
    print_prediction_results(res)

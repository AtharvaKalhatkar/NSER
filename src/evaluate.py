"""
Comprehensive Multi-Condition Evaluation Pipeline for Noise-Robust Speech Emotion Recognition.
Features:
  - Strict Speaker-Disjoint Blind Testing (Actors 21-24: 960 spectrograms across 4 conditions)
  - Per-SNR Robustness Breakdown (Clean, 20 dB, 10 dB, 0 dB SNR + Consistency Rate vs Clean)
  - Per-Noise-Soundscape Breakdown (White, Pink, Traffic, Babble)
  - Edge Deployment Benchmark (FP32 vs Dynamic INT8 Quantized Size & Inference Latency)
  - Generates Confusion Matrix, SNR Robustness Chart, Per-Class F1 Chart, TXT & JSON reports
"""

import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src import config
from src.dataset import SERTensorDataset, build_or_load_feature_cache
from src.model import HybridCNNBiLSTM, count_parameters
from src.noise_augmentation import NOISE_TYPE_NAMES


def load_best_model(checkpoint_path: Path = None) -> tuple[nn.Module, dict]:
    if checkpoint_path is None:
        checkpoint_path = config.CHECKPOINT_DIR / "best_hybrid_ser_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
    model = HybridCNNBiLSTM().to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(
        f"Loaded trained model: {checkpoint_path.name} "
        f"(Epoch: {checkpoint.get('epoch', '?')}, Val Acc: {checkpoint.get('val_acc', 0):.2f}%)"
    )
    return model, checkpoint


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    dataset: SERTensorDataset,
    batch_size: int = 32,
    device: torch.device = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if device is None:
        device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_preds, all_targets, all_probs = [], [], []
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        logits = model(x_batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        all_preds.extend(preds)
        all_targets.extend(y_batch.numpy())
        all_probs.extend(probs)
    return np.array(all_targets), np.array(all_preds), np.array(all_probs)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], save_path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(8.8, 7.2), dpi=250)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[l.title() for l in labels],
        yticklabels=[l.title() for l in labels],
        cbar=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(
        f"Categorical Confusion Matrix — Unseen Test Set (Actors 21-24, N={len(y_true)})",
        fontsize=12,
        fontweight="bold",
        pad=12,
        color="#0f172a",
    )
    ax.set_xlabel("Predicted Emotion Label", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Ground Truth Label", fontsize=10, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close()


def plot_snr_robustness_chart(snr_metrics: list[dict], save_path: Path):
    """Generates grouped bar + consistency line chart across Clean, 20 dB, 10 dB, and 0 dB."""
    names = [m["label"] for m in snr_metrics]
    accs = [m["accuracy"] for m in snr_metrics]
    f1s = [m["macro_f1"] for m in snr_metrics]
    cons = [m["consistency_vs_clean"] for m in snr_metrics]

    x = np.arange(len(names))
    w = 0.28

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=250)
    b1 = ax.bar(x - w / 2, accs, width=w, label="Classification Accuracy (%)", color="#2563eb", zorder=3)
    b2 = ax.bar(x + w / 2, f1s, width=w, label="Macro F1-Score (%)", color="#7c3aed", zorder=3)
    ax.plot(x, cons, label="Prediction Consistency vs Clean (%)", color="#16a34a", marker="o", linewidth=2.4, markersize=7, zorder=4)
    ax.axhline(12.5, color="#dc2626", linestyle="--", linewidth=1.4, label="Random Chance Baseline (12.5%)", zorder=2)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#5b21b6")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
    ax.set_title("Multi-Condition Noise Robustness Performance (Unseen Test Actors 21-24)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close()


def plot_per_class_f1_chart(per_class: list[dict], save_path: Path):
    """Generates horizontal grouped bar chart of Precision, Recall, and F1 per emotion."""
    emotions = [r["emotion"].title() for r in per_class]
    prec = [r["precision"] for r in per_class]
    rec = [r["recall"] for r in per_class]
    f1s = [r["f1"] for r in per_class]

    y_pos = np.arange(len(emotions))
    h = 0.26

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=250)
    ax.barh(y_pos - h, prec, height=h, label="Precision (%)", color="#0ea5e9", zorder=3)
    ax.barh(y_pos, rec, height=h, label="Recall (%)", color="#10b981", zorder=3)
    bars_f1 = ax.barh(y_pos + h, f1s, height=h, label="F1-Score (%)", color="#1e40af", zorder=3)

    for bar in bars_f1:
        w = bar.get_width()
        ax.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(emotions, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Score (%)", fontsize=10, fontweight="bold")
    ax.set_title("Per-Emotion Precision, Recall & F1-Score (Multi-Condition Test Set)", fontsize=11.5, fontweight="bold", pad=28)
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=8.8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close()


@torch.inference_mode()
def benchmark_latency_and_quantization(fp32_model: nn.Module, test_dataset: SERTensorDataset) -> dict:
    # Always benchmark edge CPU latency fairly regardless of GPU availability
    cpu_model = fp32_model.cpu()
    cpu_model.eval()
    dummy = torch.randn(1, 1, config.N_MELS, 301)
    for _ in range(5):
        _ = cpu_model(dummy)

    t0 = time.time()
    runs = 20
    for _ in range(runs):
        _ = cpu_model(dummy)
    fp32_ms = ((time.time() - t0) * 1000.0) / runs

    ckpt_path = config.CHECKPOINT_DIR / "best_hybrid_ser_model.pth"
    fp32_mb = ckpt_path.stat().st_size / (1024 * 1024) if ckpt_path.exists() else 0.0

    result = {
        "parameters": int(count_parameters(cpu_model)),
        "fp32_size_mb": round(fp32_mb, 2),
        "fp32_latency_ms": round(fp32_ms, 2),
        "int8_supported": False,
        "int8_size_mb": None,
        "int8_latency_ms": None,
        "int8_accuracy": None,
    }

    tmp_path = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q_model = torch.ao.quantization.quantize_dynamic(
                cpu_model, {nn.LSTM, nn.Linear}, dtype=torch.qint8
            )
        q_model.eval()
        for _ in range(5):
            _ = q_model(dummy)
        t1 = time.time()
        for _ in range(runs):
            _ = q_model(dummy)
        int8_ms = ((time.time() - t1) * 1000.0) / runs

        tmp = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        torch.save(q_model.state_dict(), tmp_path)
        int8_mb = tmp_path.stat().st_size / (1024 * 1024)

        yt_q, yp_q, _ = predict_dataset(q_model, test_dataset, device=torch.device("cpu"))
        int8_acc = float(np.mean(yt_q == yp_q) * 100.0)

        result.update({
            "int8_supported": True,
            "int8_size_mb": round(int8_mb, 2),
            "int8_latency_ms": round(int8_ms, 2),
            "int8_accuracy": round(int8_acc, 2),
        })
    except Exception:
        pass
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return result


def run_evaluation(checkpoint_path: Path = None):
    print("=" * 70)
    print("RUNNING MULTI-CONDITION BENCHMARK EVALUATION (ACTORS 21-24)")
    print("=" * 70)

    model, ckpt = load_best_model(checkpoint_path)
    X_mmap, y, actors, snrs, noise_types, file_names = build_or_load_feature_cache()

    test_idx = np.where(np.isin(actors, config.TEST_ACTORS))[0]
    test_dataset = SERTensorDataset(X_mmap, test_idx, y, actors, snrs, noise_types, augment=False)

    y_true, y_pred, _ = predict_dataset(model, test_dataset)
    test_snrs = snrs[test_idx]
    test_ntypes = noise_types[test_idx]
    test_names = [file_names[i] for i in test_idx]

    overall_acc = float(np.mean(y_true == y_pred) * 100.0)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0)
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0)

    # Map each test utterance stem (e.g. "03-01-05-01-01-01-21") -> clean prediction
    clean_pred_by_stem = {}
    stems = []
    for k, fname in enumerate(test_names):
        stem = "_".join(Path(fname).stem.split("_")[:1])
        stems.append(stem)
        if np.isclose(test_snrs[k], 999.0):
            clean_pred_by_stem[stem] = int(y_pred[k])

    # Per-SNR Breakdown
    snr_buckets = [
        (999.0, "Clean (inf)"),
        (20.0, "20 dB SNR"),
        (10.0, "10 dB SNR"),
        (0.0, "0 dB SNR"),
    ]
    snr_metrics = []
    for snr_val, label in snr_buckets:
        mask = np.isclose(test_snrs, snr_val)
        yt_s = y_true[mask]
        yp_s = y_pred[mask]
        acc_s = float(np.mean(yt_s == yp_s) * 100.0)
        mf1_s = float(f1_score(yt_s, yp_s, average="macro", zero_division=0) * 100.0)
        wf1_s = float(f1_score(yt_s, yp_s, average="weighted", zero_division=0) * 100.0)

        if np.isclose(snr_val, 999.0):
            consistency = 100.0
        else:
            matches = [
                int(y_pred[idx_k]) == clean_pred_by_stem.get(stems[idx_k], -1)
                for idx_k in np.where(mask)[0]
            ]
            consistency = float(np.mean(matches) * 100.0) if matches else 0.0

        snr_metrics.append({
            "snr_db": snr_val,
            "label": label,
            "samples": int(mask.sum()),
            "accuracy": round(acc_s, 2),
            "macro_f1": round(mf1_s, 2),
            "weighted_f1": round(wf1_s, 2),
            "consistency_vs_clean": round(consistency, 2),
        })

    # Per-Noise Soundscape Breakdown
    noise_type_metrics = []
    for nt in NOISE_TYPE_NAMES:
        mask = (test_ntypes == nt)
        if mask.sum() > 0:
            acc_nt = float(np.mean(y_true[mask] == y_pred[mask]) * 100.0)
            mf1_nt = float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0) * 100.0)
            noise_type_metrics.append({
                "noise_type": nt,
                "samples": int(mask.sum()),
                "accuracy": round(acc_nt, 2),
                "macro_f1": round(mf1_nt, 2),
            })

    # Per-Emotion Breakdown
    report_dict = classification_report(
        y_true, y_pred, target_names=config.EMOTION_LABELS, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, target_names=config.EMOTION_LABELS, digits=4, zero_division=0
    )
    per_class = []
    for emo in config.EMOTION_LABELS:
        d_emo = report_dict[emo]
        per_class.append({
            "emotion": emo,
            "precision": round(d_emo["precision"] * 100.0, 2),
            "recall": round(d_emo["recall"] * 100.0, 2),
            "f1": round(d_emo["f1-score"] * 100.0, 2),
            "support": int(d_emo["support"]),
        })

    # Hardware & Quantization Benchmark
    edge_bench = benchmark_latency_and_quantization(model, test_dataset)

    print(f"\nBenchmark Results (Strictly Blind LOSO Test — Actors 21-24, N={len(y_true)} samples):")
    print(f"  Overall Test Accuracy: {overall_acc:.2f}% (Chance Baseline: 12.50%)")
    print(f"  Macro F1-Score:        {macro_f1:.2f}%")
    print(f"  Weighted F1-Score:     {weighted_f1:.2f}%")
    print("\nBreakdown by Noise Condition:")
    for sm in snr_metrics:
        print(
            f"  • {sm['label']:<12}: Acc={sm['accuracy']:5.2f}% | "
            f"Macro-F1={sm['macro_f1']:5.2f}% | Consistency={sm['consistency_vs_clean']:5.2f}% ({sm['samples']} clips)"
        )
    if noise_type_metrics:
        print("\nBreakdown by Noise Soundscape (across 0–20 dB SNR):")
        for nm in noise_type_metrics:
            print(f"  • {nm['noise_type'].title():<10}: Acc={nm['accuracy']:5.2f}% | Macro-F1={nm['macro_f1']:5.2f}% ({nm['samples']} clips)")

    print(f"\nEdge Inference Benchmark:")
    print(f"  • FP32 Params: {edge_bench['parameters']:,} | Size: {edge_bench['fp32_size_mb']} MB | Latency: {edge_bench['fp32_latency_ms']} ms")
    if edge_bench["int8_supported"]:
        print(f"  • INT8 Quantized Size: {edge_bench['int8_size_mb']} MB | Latency: {edge_bench['int8_latency_ms']} ms | Acc: {edge_bench['int8_accuracy']}%")

    print(f"\nPer-Emotion Detailed Performance:\n{report_text}")

    # Plots
    cm_path = config.OUTPUT_DIR / "confusion_matrix.png"
    snr_chart_path = config.OUTPUT_DIR / "snr_robustness_comparison.png"
    f1_chart_path = config.OUTPUT_DIR / "per_class_f1_chart.png"

    plot_confusion_matrix(y_true, y_pred, config.EMOTION_LABELS, cm_path)
    plot_snr_robustness_chart(snr_metrics, snr_chart_path)
    plot_per_class_f1_chart(per_class, f1_chart_path)

    # Reports
    report_path = config.OUTPUT_DIR / "test_classification_report.txt"
    with open(report_path, "w") as f:
        f.write("NOISE-ROBUST SPEECH EMOTION RECOGNITION (SER) - TEST REPORT\n")
        f.write("Protocol: Strict Speaker-Disjoint Leave-One-Speaker-Out (LOSO)\n")
        f.write(f"Test Set: Actors 21-24 ({len(y_true)} Multi-Condition Samples)\n")
        f.write("=" * 64 + "\n")
        f.write(f"Test Accuracy:  {overall_acc:.2f}%\n")
        f.write(f"Macro F1-Score: {macro_f1:.2f}%\n")
        f.write(f"Weighted F1:    {weighted_f1:.2f}%\n\n")
        f.write("Per-SNR Condition Breakdown:\n")
        for sm in snr_metrics:
            f.write(
                f"  {sm['label']:<12}: Acc={sm['accuracy']:5.2f}% | "
                f"Macro-F1={sm['macro_f1']:5.2f}% | Consistency={sm['consistency_vs_clean']:5.2f}%\n"
            )
        f.write("\n" + report_text)

    summary_path = config.OUTPUT_DIR / "evaluation_summary.json"
    summary_data = {
        "protocol": "Strict Speaker-Disjoint LOSO (Train: 01-16, Val: 17-20, Test: 21-24)",
        "checkpoint_epoch": int(ckpt.get("epoch", 0)),
        "checkpoint_val_acc": round(float(ckpt.get("val_acc", 0.0)), 2),
        "total_test_samples": int(len(y_true)),
        "accuracy": round(overall_acc, 2),
        "macro_f1": round(macro_f1, 2),
        "weighted_f1": round(weighted_f1, 2),
        "snr_breakdown": snr_metrics,
        "noise_type_breakdown": noise_type_metrics,
        "per_class": per_class,
        "edge_benchmark": edge_bench,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"Saved: {cm_path.name}, {snr_chart_path.name}, {f1_chart_path.name}, {report_path.name}, {summary_path.name}")
    print("=" * 70)
    return summary_data


if __name__ == "__main__":
    run_evaluation()

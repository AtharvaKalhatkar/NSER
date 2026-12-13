"""
Lightweight, Robust Multi-Condition Training Pipeline for Hybrid 2D CNN - BiLSTM SER Model.
Features:
  - Live progress bar in terminal (tqdm) + JSON status file for dashboard polling
  - Zero-copy memory-mapped dataset streaming (< 450 MB RAM, zero swap)
  - Strict CPU safety: thread capping (4 threads)
  - Speaker-disjoint LOSO validation monitoring across Clean + 20/10/0 dB SNR
  - CrossEntropyLoss(label_smoothing=0.05) + AdamW + OneCycleLR scheduler
  - Incremental saving of Training/Validation Curves & Checkpoints
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src import config
from src.dataset import get_loso_dataloaders
from src.model import HybridCNNBiLSTM

PROGRESS_FILE = config.OUTPUT_DIR / "training_progress.json"
_EPOCH_START = 0.0


def _write_progress(
    status: str,
    epoch: int,
    total_epochs: int,
    batch: int,
    total_batches: int,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float,
    best_val_acc: float,
    elapsed: float,
    eta: float,
    history: dict,
    stopped_early: bool = False,
    stop_reason: str = "",
):
    if status == "done":
        overall_pct = 100.0
        epoch_pct = 100.0
    else:
        overall_pct = round(
            100.0 * ((max(epoch, 1) - 1) + batch / max(total_batches, 1)) / max(total_epochs, 1), 1
        )
        epoch_pct = round(100.0 * batch / max(total_batches, 1), 1)

    data = {
        "status": status,
        "epoch": epoch,
        "total_epochs": total_epochs,
        "batch": batch,
        "total_batches": total_batches,
        "epoch_pct": epoch_pct,
        "overall_pct": overall_pct,
        "train_loss": round(float(train_loss), 4),
        "train_acc": round(float(train_acc), 2),
        "val_loss": round(float(val_loss), 4),
        "val_acc": round(float(val_acc), 2),
        "best_val_acc": round(float(best_val_acc), 2),
        "elapsed_min": round(elapsed / 60.0, 1),
        "eta_min": round(max(eta, 0.0) / 60.0, 1),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "history": history,
        "ts": time.time(),
    }
    tmp_file = PROGRESS_FILE.with_suffix(".tmp")
    with open(tmp_file, "w") as f:
        json.dump(data, f)
    tmp_file.replace(PROGRESS_FILE)


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    best_val_acc: float,
    elapsed_so_far: float,
    history: dict,
    total_batches_per_epoch: int,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    try:
        from tqdm import tqdm
        bar = tqdm(
            enumerate(dataloader, 1),
            total=len(dataloader),
            desc=f"  Epoch {epoch:02d}/{total_epochs} [Train]",
            ncols=92,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            colour="blue",
        )
        use_tqdm = True
    except ImportError:
        bar = enumerate(dataloader, 1)
        use_tqdm = False

    for batch_idx, (x_batch, y_batch) in bar:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        bs = len(y_batch)
        total_loss += loss.item() * bs
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y_batch).sum().item()
        total += bs

        running_loss = total_loss / total
        running_acc = 100.0 * correct / total

        if use_tqdm:
            bar.set_postfix(loss=f"{running_loss:.4f}", acc=f"{running_acc:.1f}%")

        if batch_idx % 4 == 0 or batch_idx == total_batches_per_epoch:
            elapsed = elapsed_so_far + (time.time() - _EPOCH_START)
            epochs_done_frac = max((epoch - 1) + (batch_idx / max(total_batches_per_epoch, 1)), 0.15)
            avg_sec_per_epoch = elapsed / epochs_done_frac
            eta = avg_sec_per_epoch * max(total_epochs - epochs_done_frac, 0.0)
            _write_progress(
                "training",
                epoch,
                total_epochs,
                batch_idx,
                total_batches_per_epoch,
                running_loss,
                running_acc,
                history["val_loss"][-1] if history["val_loss"] else 0.0,
                history["val_acc"][-1] if history["val_acc"] else 0.0,
                best_val_acc,
                elapsed,
                eta,
                history,
            )

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate_epoch(model: nn.Module, dataloader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    try:
        from tqdm import tqdm
        bar = tqdm(
            dataloader,
            desc="             [Val  ]",
            ncols=92,
            colour="green",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )
    except ImportError:
        bar = dataloader

    for x_batch, y_batch in bar:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, 100.0 * correct / total


def plot_and_save_curves(history: dict, save_path: Path):
    """Generates professional dual-panel training curves."""
    if not history.get("train_loss"):
        return
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)

    ax1.plot(epochs, history["train_loss"], label="Training Loss", color="#2563eb", linewidth=2.2, marker="o", markersize=3.5)
    ax1.plot(epochs, history["val_loss"], label="Validation Loss (Unseen)", color="#ea580c", linewidth=2.2, linestyle="--", marker="s", markersize=3.5)
    ax1.set_title("Cross-Entropy Loss vs. Epochs (Multi-Condition)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Training Accuracy", color="#16a34a", linewidth=2.2, marker="o", markersize=3.5)
    ax2.plot(epochs, history["val_acc"], label="Validation Accuracy (Unseen)", color="#7c3aed", linewidth=2.2, linestyle="--", marker="s", markersize=3.5)
    best_acc = max(history["val_acc"])
    best_ep = history["val_acc"].index(best_acc) + 1
    ax2.scatter([best_ep], [best_acc], color="#dc2626", zorder=5, s=55, label=f"Best Val: {best_acc:.1f}% (Ep {best_ep})")
    ax2.set_title("Classification Accuracy (%) vs. Epochs", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 100)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close()


def train_model(
    max_epochs: int = config.MAX_EPOCHS,
    patience: int = config.PATIENCE,
    batch_size: int = config.BATCH_SIZE,
    max_lr: float = 0.0015,
):
    global _EPOCH_START

    print("\n" + "═" * 70)
    print("  🚀 HYBRID 2D CNN-BiLSTM MULTI-CONDITION TRAINING — Group 14")
    print(f"  Device: {config.DEVICE}  |  CPU Threads: {config.CPU_NUM_THREADS}  |  Batch: {batch_size}  |  Max Epochs: {max_epochs}")
    print("═" * 70, flush=True)

    train_loader, val_loader, _ = get_loso_dataloaders(batch_size=batch_size)
    total_batches = len(train_loader)

    model = HybridCNNBiLSTM().to(config.DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=max_lr / 3.0, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=max_epochs,
        steps_per_epoch=total_batches,
        pct_start=0.25,
        anneal_strategy="cos",
    )

    best_checkpoint = config.CHECKPOINT_DIR / "best_hybrid_ser_model.pth"
    history_file = config.OUTPUT_DIR / "training_history.json"
    curves_file = config.OUTPUT_DIR / "training_validation_curves.png"
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_times": []}

    best_val_acc = 0.0
    best_epoch = 0
    stopped_early = False
    stop_reason = ""
    patience_ctr = 0
    start_total = time.time()

    _write_progress("training", 1, max_epochs, 0, total_batches, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, history)

    epoch = 0
    train_loss = train_acc = val_loss = val_acc = 0.0

    for epoch in range(1, max_epochs + 1):
        _EPOCH_START = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, config.DEVICE,
            epoch, max_epochs, best_val_acc, time.time() - start_total, history, total_batches
        )
        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, config.DEVICE)
        t_epoch = time.time() - _EPOCH_START

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_times"].append(t_epoch)

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_ctr = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "val_acc": val_acc,
                    "config": {
                        "num_classes": config.NUM_CLASSES,
                        "sample_rate": config.SAMPLE_RATE,
                        "target_samples": config.TARGET_SAMPLES,
                    },
                },
                best_checkpoint,
            )
            star = "  ⭐ BEST SAVED"
        else:
            patience_ctr += 1
            star = ""

        # Persist history & plot after every epoch so live results are always up to date
        with open(history_file, "w") as f:
            json.dump(history, f, indent=2)
        plot_and_save_curves(history, curves_file)

        elapsed = time.time() - start_total
        avg_sec = elapsed / epoch
        eta = avg_sec * (max_epochs - epoch)
        _write_progress(
            "training", epoch, max_epochs, total_batches, total_batches,
            train_loss, train_acc, val_loss, val_acc, best_val_acc, elapsed, eta, history
        )

        print(
            f"\n  ✅ Epoch [{epoch:02d}/{max_epochs}] "
            f"Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"Time: {t_epoch:.1f}s{star}",
            flush=True,
        )

        if patience_ctr >= patience:
            stopped_early = True
            stop_reason = (
                f"Early stopping triggered at Epoch {epoch}/{max_epochs}. "
                f"Peak Val Acc {best_val_acc:.2f}% preserved from Epoch {best_epoch}."
            )
            print(f"\n  ⏹  {stop_reason}", flush=True)
            break

    total_dur = time.time() - start_total
    print("\n" + "═" * 70)
    print(f"  ✅ TRAINING COMPLETED in {total_dur/60:.1f} min  |  Best Val Acc: {best_val_acc:.2f}% (Ep {best_epoch})")
    print("═" * 70, flush=True)

    final_reason = stop_reason if stopped_early else f"Completed {max_epochs} epochs cleanly. Best Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch})."
    _write_progress(
        "done", epoch, max_epochs, total_batches, total_batches,
        train_loss, train_acc, val_loss, val_acc, best_val_acc, total_dur, 0.0,
        history, stopped_early=stopped_early, stop_reason=final_reason
    )

    return best_checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=config.PATIENCE)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--max-lr", type=float, default=0.0015)
    args = parser.parse_args()
    train_model(max_epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, max_lr=args.max_lr)

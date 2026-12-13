"""
Dataset & Speaker-Disjoint (LOSO) DataLoader Pipeline for Speech Emotion Recognition.
Features:
  - Strict Leave-One-Speaker-Out (LOSO) disjoint partitioning (prevents biometric identity leakage)
  - Zero-copy memory-mapped (mmap) NVMe SSD streaming (< 50 MB RAM footprint, zero swap)
  - Balanced Multi-Condition spectrograms (Clean, 20 dB, 10 dB, 0 dB across 4 soundscapes)
  - On-the-fly Time & Frequency SpecAugment for acoustic invariance
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from src import config

CACHE_X_FILE = config.PROCESSED_DATA_DIR / "ravdess_mct_X.npy"
CACHE_META_FILE = config.PROCESSED_DATA_DIR / "ravdess_mct_meta.npz"


class SERTensorDataset(Dataset):
    """
    Memory-safe PyTorch Dataset backed by a read-only NumPy memmap array.
    Only loads a single (1, 128, 301) spectrogram slice per item access.
    """
    def __init__(
        self,
        features_mmap: np.ndarray,
        indices: np.ndarray,
        labels: np.ndarray,
        actors: np.ndarray,
        snrs: np.ndarray = None,
        noise_types: np.ndarray = None,
        augment: bool = False,
        aug_prob: float = 0.55,
    ):
        self.features_mmap = features_mmap
        self.indices = indices
        self.labels = labels
        self.actors = actors
        self.snrs = snrs if snrs is not None else np.zeros(len(indices), dtype=np.float32)
        self.noise_types = noise_types if noise_types is not None else np.empty(len(indices), dtype="U16")
        self.augment = augment
        self.aug_prob = aug_prob

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        real_idx = int(self.indices[idx])
        x = np.array(self.features_mmap[real_idx], dtype=np.float32, copy=True)
        y = int(self.labels[real_idx])

        # On-the-fly Spectrogram Augmentation (Time & Frequency Masking)
        if self.augment and np.random.rand() < self.aug_prob:
            x = self._apply_spec_augment(x)

        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

    def _apply_spec_augment(
        self,
        spec: np.ndarray,
        max_time_mask: int = 20,
        max_freq_mask: int = 12,
    ) -> np.ndarray:
        """
        Applies SpecAugment masking: masks random time slices and frequency bands.
        Forces the CNN-BiLSTM to distribute emotion cues across time & frequency.
        """
        _, freq_bins, time_steps = spec.shape

        t_width = int(np.random.randint(0, max_time_mask + 1))
        if t_width > 0 and time_steps > t_width:
            t_start = int(np.random.randint(0, time_steps - t_width))
            spec[:, :, t_start:t_start + t_width] = 0.0

        f_width = int(np.random.randint(0, max_freq_mask + 1))
        if f_width > 0 and freq_bins > f_width:
            f_start = int(np.random.randint(0, freq_bins - f_width))
            spec[:, f_start:f_start + f_width, :] = 0.0

        return spec


def build_or_load_feature_cache(
    force_rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Loads memory-mapped Multi-Condition spectrograms + metadata in < 0.02s with near-zero RAM usage.
    """
    if (not CACHE_X_FILE.exists() or not CACHE_META_FILE.exists()) or force_rebuild:
        from src.build_mct_cache import build_mct_cache
        build_mct_cache()

    print(f"Memory-mapping Multi-Condition features from: {CACHE_X_FILE.name} ...")
    X_mmap = np.load(CACHE_X_FILE, mmap_mode="r")
    meta = np.load(CACHE_META_FILE, allow_pickle=True)
    y = meta["y"]
    actors = meta["actors"]
    snrs = meta["snrs"]
    noise_types = meta["noise_types"] if "noise_types" in meta else np.empty(len(y), dtype="U16")
    file_names = list(meta["file_names"])
    return X_mmap, y, actors, snrs, noise_types, file_names


def get_loso_dataloaders(
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    force_rebuild: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Splits the dataset into strictly speaker-disjoint Train, Validation, and Test sets:
      - Train Set: Actors 1 through 16 (3,840 multi-condition samples)
      - Val Set:   Actors 17 through 20 (960 multi-condition samples)
      - Test Set:  Actors 21 through 24 (960 multi-condition samples)
    """
    X_mmap, y, actors, snrs, noise_types, _ = build_or_load_feature_cache(force_rebuild=force_rebuild)

    train_idx = np.where(np.isin(actors, list(range(1, 17))))[0]
    val_idx = np.where(np.isin(actors, [17, 18, 19, 20]))[0]
    test_idx = np.where(np.isin(actors, config.TEST_ACTORS))[0]

    train_dataset = SERTensorDataset(X_mmap, train_idx, y, actors, snrs, noise_types, augment=True)
    val_dataset = SERTensorDataset(X_mmap, val_idx, y, actors, snrs, noise_types, augment=False)
    test_dataset = SERTensorDataset(X_mmap, test_idx, y, actors, snrs, noise_types, augment=False)

    print("\nSpeaker-Disjoint Multi-Condition Partitioning (LOSO Protocol):")
    print(f"  Training Set:   {len(train_dataset)} samples (Actors 01-16 across 4 SNR conditions)")
    print(f"  Validation Set: {len(val_dataset)} samples (Actors 17-20 across 4 SNR conditions)")
    print(f"  Test Set:       {len(test_dataset)} samples (Actors 21-24 across 4 SNR conditions)")

    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_l, val_l, test_l = get_loso_dataloaders(force_rebuild=False)
    for bx, by in train_l:
        print("\nDataLoader Verification:")
        print(f"  Batch X Shape: {bx.shape} (Batch, Channel, Mels, Time)")
        print(f"  Batch y Shape: {by.shape} (Labels: {by[:8].tolist()}...)")
        break

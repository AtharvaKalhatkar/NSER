"""
Multi-Condition Training (MCT) Memory-Mapped Feature Cache Builder.
Extracts 128-band CMVN Log-Mel Spectrograms for all 1,440 RAVDESS files across 4 acoustic conditions:
  1. Clean Audio (SNR: inf -> stored as 999.0)
  2. 20 dB SNR (balanced across White, Pink, Traffic, Babble noise)
  3. 10 dB SNR (balanced across White, Pink, Traffic, Babble noise)
  4. 0 dB SNR  (balanced across White, Pink, Traffic, Babble noise)
Total Dataset: 1,440 x 4 = 5,760 Spectrograms saved as zero-copy mmap `.npy` for instant RAM-safe loading.
"""

import sys
import time
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src import config
from src.feature_extraction import process_file_to_tensor, parse_ravdess_filename
from src.noise_augmentation import NOISE_TYPE_NAMES

CACHE_X_FILE = config.PROCESSED_DATA_DIR / "ravdess_mct_X.npy"
CACHE_META_FILE = config.PROCESSED_DATA_DIR / "ravdess_mct_meta.npz"
OLD_NPZ_FILE = config.PROCESSED_DATA_DIR / "ravdess_mct_128.npz"

NOISE_CONDITIONS = [
    {"name": "clean", "snr": None},
    {"name": "20db",  "snr": 20.0},
    {"name": "10db",  "snr": 10.0},
    {"name": "0db",   "snr": 0.0},
]


def deterministic_seed(file_name: str, cond_idx: int) -> int:
    return (zlib.crc32(file_name.encode("utf-8")) + cond_idx * 977) & 0x7FFFFFFF


def build_mct_cache():
    print("=" * 70)
    print("BUILDING BALANCED MULTI-CONDITION MMAP CACHE (Clean + 20/10/0 dB SNR)")
    print("=" * 70)

    raw_files = sorted(list(config.RAW_DATA_DIR.glob("**/*.wav")))
    if not raw_files:
        from src.setup_dataset import ensure_dataset
        ensure_dataset()
        raw_files = sorted(list(config.RAW_DATA_DIR.glob("**/*.wav")))
    total_files = len(raw_files)
    if total_files == 0:
        raise FileNotFoundError(f"No WAV files found in: {config.RAW_DATA_DIR}")

    total_samples = total_files * len(NOISE_CONDITIONS)
    print(f"Ingesting {total_files} files x {len(NOISE_CONDITIONS)} conditions = {total_samples} spectrograms...")

    # Probe exact tensor shape from first sample
    probe_tensor, _, _, _ = process_file_to_tensor(raw_files[0], augment=False)
    sample_shape = probe_tensor.shape  # (1, 128, 301)

    tmp_x = config.PROCESSED_DATA_DIR / "ravdess_mct_X.tmp.npy"
    X_mmap = np.lib.format.open_memmap(
        tmp_x, mode="w+", dtype=np.float32, shape=(total_samples, *sample_shape)
    )

    labels_arr = np.zeros(total_samples, dtype=np.int64)
    actors_arr = np.zeros(total_samples, dtype=np.int64)
    snrs_arr = np.zeros(total_samples, dtype=np.float32)
    noise_types_arr = np.empty(total_samples, dtype="U16")
    names_arr = np.empty(total_samples, dtype="U64")

    t0 = time.time()
    idx = 0

    for i, fpath in enumerate(raw_files):
        for cond_idx, cond in enumerate(NOISE_CONDITIONS):
            snr_val = cond["snr"]
            add_n = snr_val is not None
            s_val = snr_val if add_n else 15.0

            # Rotate evenly across White, Pink, Traffic, Babble for every SNR bucket
            noise_type_idx = ((i + cond_idx) % len(NOISE_TYPE_NAMES)) if add_n else None
            noise_name = NOISE_TYPE_NAMES[noise_type_idx] if add_n else "clean"
            seed = deterministic_seed(fpath.name, cond_idx) if add_n else None

            tensor, label, actor, actual_snr = process_file_to_tensor(
                fpath,
                augment=add_n,
                snr_db=s_val,
                noise_type_idx=noise_type_idx,
                seed=seed,
            )

            X_mmap[idx] = tensor.numpy()
            labels_arr[idx] = label
            actors_arr[idx] = actor
            snrs_arr[idx] = float(snr_val) if add_n else 999.0
            noise_types_arr[idx] = noise_name
            names_arr[idx] = f"{fpath.stem}_{cond['name']}_{noise_name}.wav"
            idx += 1

        if (i + 1) % 150 == 0 or (i + 1) == total_files:
            X_mmap.flush()
            elapsed = time.time() - t0
            rate = idx / max(elapsed, 0.1)
            eta = (total_samples - idx) / max(rate, 0.1)
            print(
                f"  Processed {i+1:4d}/{total_files} files "
                f"[{idx:4d}/{total_samples} samples] ({idx/total_samples*100:5.1f}%) | "
                f"{rate:.1f} samp/s | ETA: {eta:.0f}s"
            )

    X_mmap.flush()
    del X_mmap

    tmp_x.replace(CACHE_X_FILE)
    np.savez(
        CACHE_META_FILE,
        y=labels_arr,
        actors=actors_arr,
        snrs=snrs_arr,
        noise_types=noise_types_arr,
        file_names=names_arr,
    )

    if OLD_NPZ_FILE.exists():
        OLD_NPZ_FILE.unlink()
        print(f"Removed redundant compressed archive {OLD_NPZ_FILE.name} to save disk space.")

    total_time = time.time() - t0
    print(f"\n✅ Multi-Condition Mmap Cache SAVED:")
    print(f"  X:    {CACHE_X_FILE.name} ({CACHE_X_FILE.stat().st_size / (1024*1024):.1f} MB)")
    print(f"  Meta: {CACHE_META_FILE.name} ({CACHE_META_FILE.stat().st_size / 1024:.1f} KB)")
    print(f"  Total build time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print("=" * 70)
    return CACHE_X_FILE, CACHE_META_FILE


if __name__ == "__main__":
    build_mct_cache()

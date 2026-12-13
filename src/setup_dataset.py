"""
Automatic RAVDESS Dataset Downloader & Organizer for Portable Setups.
Downloads or extracts the 1,440 RAVDESS Speech WAV files (Actors 01-24, ~208.5 MB zip)
into `data/raw/ravdess/Actor_01..Actor_24`.
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config

ZENODO_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
EXPECTED_MD5 = "bc696df654c87fed845eb13823edef8a"


def count_existing_wavs() -> int:
    if not config.RAW_DATA_DIR.exists():
        return 0
    return sum(1 for _ in config.RAW_DATA_DIR.glob("**/*.wav"))


def download_with_progress(url: str, dest: Path):
    print(f"Downloading RAVDESS Speech Dataset (~208.5 MB) from Zenodo...")
    print(f"  URL: {url}")

    def _hook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100.0, downloaded * 100.0 / total_size)
            mb_done = downloaded / (1024 * 1024)
            mb_tot = total_size / (1024 * 1024)
            print(f"\r  Progress: {pct:5.1f}% ({mb_done:.1f} / {mb_tot:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_hook)
    print("\n  Download finished!")


def verify_md5(file_path: Path, expected: str) -> bool:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    return digest == expected


def extract_ravdess_zip(zip_path: Path):
    print(f"Extracting {zip_path.name} into {config.RAW_DATA_DIR} ...")
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_extract = config.DATA_DIR / "_tmp_extract"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    tmp_extract.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_extract)

    # Locate all WAV files anywhere inside extracted zip and normalize under Actor_XX/
    moved = 0
    for wav in tmp_extract.glob("**/*.wav"):
        # Skip song files if user passed a full zip containing speech+song ("03-02-..." is song, "03-01-..." is speech)
        parts = wav.stem.split("-")
        if len(parts) < 7 or parts[1] != "01":
            continue
        actor_num = int(parts[6])
        actor_dir = config.RAW_DATA_DIR / f"Actor_{actor_num:02d}"
        actor_dir.mkdir(parents=True, exist_ok=True)
        dest_file = actor_dir / wav.name
        if not dest_file.exists():
            shutil.move(str(wav), str(dest_file))
        moved += 1

    shutil.rmtree(tmp_extract, ignore_errors=True)
    print(f"Organized {moved} speech WAV files under {config.RAW_DATA_DIR}")


def ensure_dataset(zip_override: str = None, keep_zip: bool = False):
    existing = count_existing_wavs()
    if existing >= 1440:
        print(f"✅ Dataset already ready: {existing} WAV files found in {config.RAW_DATA_DIR}")
        return

    print(f"Found {existing}/1440 WAV files in {config.RAW_DATA_DIR}. Setting up dataset...")
    if zip_override:
        zip_path = Path(zip_override).expanduser().resolve()
        if not zip_path.exists():
            raise FileNotFoundError(f"Zip file not found: {zip_path}")
        extract_ravdess_zip(zip_path)
    else:
        zip_path = config.DATA_DIR / "Audio_Speech_Actors_01-24.zip"
        if not zip_path.exists():
            download_with_progress(ZENODO_URL, zip_path)
        if not verify_md5(zip_path, EXPECTED_MD5):
            print("Warning: MD5 checksum mismatch — attempting extraction anyway...")
        else:
            print(f"✅ MD5 Checksum verified ({EXPECTED_MD5})")
        extract_ravdess_zip(zip_path)
        if not keep_zip and zip_path.exists():
            zip_path.unlink()

    final_count = count_existing_wavs()
    print(f"✅ Final dataset count: {final_count} WAV files ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download or extract RAVDESS Speech WAV dataset")
    parser.add_argument("--zip", type=str, default=None, help="Path to manually downloaded RAVDESS zip")
    parser.add_argument("--keep-zip", action="store_true", help="Do not delete downloaded zip after extract")
    args = parser.parse_args()
    ensure_dataset(zip_override=args.zip, keep_zip=args.keep_zip)

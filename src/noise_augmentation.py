"""
Dynamic On-The-Fly Acoustic Noise Augmentation Engine.
Implements calibrated SNR blending (0 dB to 20 dB) with diverse background soundscapes:
- Deterministic synthetic soundscapes: White Gaussian, Pink (1/f), Traffic Rumble, Multi-Talker Babble
- Real background soundscapes from audio files when placed in data/noise/
Operates on raw audio arrays with perceptual loudness normalization.
"""

import math
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src import config

NOISE_TYPE_NAMES = ["white", "pink", "traffic", "babble"]
NOISE_NAME_TO_IDX = {name: i for i, name in enumerate(NOISE_TYPE_NAMES)}


class NoiseAugmentor:
    """
    Applies calibrated additive acoustic noise at specified or randomized SNR values.
    Formula:
        SNR_linear = 10 ** (SNR_dB / 10)
        alpha = sqrt(Power_clean / (Power_noise * SNR_linear))
        x_noisy = x_clean + alpha * noise
    """
    def __init__(self, noise_dir: Path = config.NOISE_DATA_DIR):
        self.noise_dir = noise_dir
        self.noise_dir.mkdir(parents=True, exist_ok=True)
        self.noise_cache = []
        self._initialize_noise_bank()

    def _initialize_noise_bank(self):
        """Populates the noise bank with deterministic synthetic soundscapes (+ optional custom files)."""
        self._generate_synthetic_soundscapes()

        audio_files = sorted(
            list(self.noise_dir.glob("*.wav")) + list(self.noise_dir.glob("*.npy"))
        )
        for f in audio_files:
            try:
                if f.suffix == ".npy":
                    arr = np.load(f)
                else:
                    import soundfile as sf
                    arr, _ = sf.read(f)
                    if arr.ndim > 1:
                        arr = arr.mean(axis=1)
                self.noise_cache.append(arr.astype(np.float32))
            except Exception:
                pass

    def _generate_synthetic_soundscapes(self):
        """Generates reproducible environmental noises: 0=White, 1=Pink, 2=Traffic, 3=Babble."""
        rng = np.random.default_rng(2026)
        sr = config.SAMPLE_RATE
        duration_samples = int(sr * 10.0)  # 10 seconds each

        # 0. White Gaussian Noise
        white = rng.normal(0, 1.0, duration_samples).astype(np.float32)
        white = white / (np.max(np.abs(white)) + 1e-7)
        self.noise_cache.append(white)

        # 1. Pink Noise (1/f frequency decay)
        uneven = rng.standard_normal(duration_samples)
        f_trans = np.fft.rfft(uneven)
        frequencies = np.fft.rfftfreq(duration_samples, d=1.0 / sr)
        frequencies[0] = 1.0
        pink_f = f_trans / np.sqrt(frequencies)
        pink = np.fft.irfft(pink_f, n=duration_samples).astype(np.float32)
        pink = pink / (np.max(np.abs(pink)) + 1e-7)
        self.noise_cache.append(pink)

        # 2. Vehicular / Traffic Low-Frequency Rumble
        t = np.arange(duration_samples) / sr
        traffic_base = rng.normal(0, 1.0, duration_samples)
        kernel_size = int(sr * 0.005)  # 5 ms smoothing window
        traffic = np.convolve(traffic_base, np.ones(kernel_size) / kernel_size, mode="same")
        traffic += 0.3 * np.sin(2 * np.pi * 65 * t) + 0.15 * np.sin(2 * np.pi * 130 * t)
        traffic = traffic / (np.max(np.abs(traffic)) + 1e-7)
        self.noise_cache.append(traffic.astype(np.float32))

        # 3. Multi-Talker Babble-like Modulation (syllable-rhythm modulated pink noise)
        mod_1 = 0.5 * (1 + np.sin(2 * np.pi * 3.5 * t))
        mod_2 = 0.5 * (1 + np.sin(2 * np.pi * 7.0 * t + 1.2))
        babble = pink * (0.4 * mod_1 + 0.6 * mod_2)
        babble = babble / (np.max(np.abs(babble)) + 1e-7)
        self.noise_cache.append(babble.astype(np.float32))

    def resolve_noise_index(self, noise_type: str | int | None, rng: np.random.Generator) -> int:
        if isinstance(noise_type, str):
            low = noise_type.strip().lower()
            if low in NOISE_NAME_TO_IDX:
                return NOISE_NAME_TO_IDX[low]
        elif isinstance(noise_type, int) and 0 <= noise_type < len(self.noise_cache):
            return noise_type
        return int(rng.integers(0, len(self.noise_cache)))

    def _sample_noise_slice(
        self,
        length: int,
        noise_type_idx: str | int = None,
        seed: int = None
    ) -> tuple[np.ndarray, int]:
        """Selects a deterministic or random noise clip slice of exact length."""
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        idx = self.resolve_noise_index(noise_type_idx, rng)
        noise_clip = self.noise_cache[idx]

        if len(noise_clip) >= length:
            max_start = len(noise_clip) - length
            start = int(rng.integers(0, max_start + 1))
            return noise_clip[start:start + length].copy(), idx
        repeats = int(math.ceil(length / len(noise_clip)))
        tiled = np.tile(noise_clip, repeats)
        return tiled[:length].copy(), idx

    def add_noise(
        self,
        clean_audio: np.ndarray,
        snr_db: float = None,
        noise_type_idx: str | int = None,
        seed: int = None
    ) -> tuple[np.ndarray, float]:
        """
        Blends clean audio with additive noise at the specified SNR (dB).
        If snr_db is None, uniformly samples SNR from [config.SNR_MIN, config.SNR_MAX].
        """
        if snr_db is None:
            rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
            snr_db = float(rng.uniform(config.SNR_MIN, config.SNR_MAX))

        length = len(clean_audio)
        noise, _ = self._sample_noise_slice(length, noise_type_idx=noise_type_idx, seed=seed)

        p_clean = float(np.mean(clean_audio ** 2))
        if p_clean < 1e-9:
            return clean_audio.copy(), snr_db

        p_noise = float(np.mean(noise ** 2))
        if p_noise < 1e-9:
            return clean_audio.copy(), snr_db

        snr_linear = 10.0 ** (snr_db / 10.0)
        alpha = np.sqrt(p_clean / (p_noise * snr_linear))

        noisy_audio = clean_audio + alpha * noise

        # Match output peak amplitude to clean signal peak for consistent playback loudness
        clean_peak = float(np.max(np.abs(clean_audio)))
        if clean_peak < 1e-7:
            clean_peak = 0.85

        noisy_peak = float(np.max(np.abs(noisy_audio)))
        if noisy_peak > 1e-7:
            noisy_audio = noisy_audio * (clean_peak / noisy_peak)

        noisy_audio = np.clip(noisy_audio, -0.95, 0.95)
        return noisy_audio.astype(np.float32), snr_db


if __name__ == "__main__":
    augmentor = NoiseAugmentor()
    print(f"Noise bank initialized with {len(augmentor.noise_cache)} soundscapes: {NOISE_TYPE_NAMES}")
    test_clean = np.random.normal(0, 0.1, 48000).astype(np.float32)
    noisy, chosen_snr = augmentor.add_noise(test_clean, snr_db=10.0, noise_type_idx="babble", seed=42)
    print(f"Noise injection successful! Clean shape: {test_clean.shape}, Noisy shape: {noisy.shape}, SNR: {chosen_snr:.1f} dB")

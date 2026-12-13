"""
Perceptual Time-Frequency Feature Extraction Engine.
Extracts 128-band Log-Mel Spectrograms matching Review 2 Architectural Guidelines:
- Sampling: 16 kHz Mono Standardized
- Windowing: 400-sample Hamming Window (25 ms)
- Stride: 160-sample Hop Size (10 ms)
- Representation: 128 Mel Filterbanks (50 Hz to 8000 Hz)
- Output Tensor Shape: (1, 128, 251)
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import librosa
import numpy as np
import soundfile as sf
import torch

from src import config
from src.noise_augmentation import NoiseAugmentor

# Global augmentor singleton
_AUGMENTOR = None

def get_augmentor() -> NoiseAugmentor:
    global _AUGMENTOR
    if _AUGMENTOR is None:
        _AUGMENTOR = NoiseAugmentor()
    return _AUGMENTOR

def parse_ravdess_filename(file_path: Path) -> tuple[int, int]:
    """
    Parses RAVDESS standard filename: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
    Example: '03-01-05-01-02-01-12.wav' -> Emotion '05' (angry) -> label_id, Actor '12' -> 12
    """
    stem = file_path.stem
    parts = stem.split("-")
    if len(parts) < 7:
        raise ValueError(f"Invalid RAVDESS file convention: {file_path.name}")
    
    emotion_code = parts[2]
    actor_id = int(parts[6])
    
    emotion_name = config.RAVDESS_CODE_TO_EMOTION.get(emotion_code)
    if emotion_name is None:
        raise ValueError(f"Unrecognized emotion code '{emotion_code}' in {file_path.name}")
    
    label_id = config.LABEL_TO_ID[emotion_name]
    return label_id, actor_id

def standardize_audio_length(audio: np.ndarray, target_length: int = config.TARGET_SAMPLES) -> np.ndarray:
    """
    Standardizes waveform to exact target_length (48,000 samples for 3.0s @ 16kHz).
    Uses center-cropping for longer audio, symmetric zero-padding for shorter audio.
    """
    current_length = len(audio)
    if current_length == target_length:
        return audio
    elif current_length > target_length:
        start = (current_length - target_length) // 2
        return audio[start:start + target_length]
    else:
        pad_total = target_length - current_length
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(audio, (pad_left, pad_right), mode='constant', constant_values=0)

def extract_logmel_spectrogram(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    normalize: bool = True
) -> np.ndarray:
    """
    Computes 128-band Log-Mel Spectrogram with 25ms Hamming window and 10ms hop size.
    Returns array of shape: (1, 128, 251)
    """
    # STFT and Mel filterbank projection
    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
        win_length=config.WIN_LENGTH,
        window='hamming',
        n_mels=config.N_MELS,
        fmin=config.F_MIN,
        fmax=config.F_MAX,
        power=2.0
    )
    
    # Log compression: dB scale (fixed ref=1.0 for cross-condition consistency)
    log_mel = librosa.power_to_db(mel_spectrogram, ref=1.0, top_db=80.0)
    
    # Per-frequency-channel CMVN (Cepstral Mean & Variance Normalization across time axis)
    # Crucial for noise robustness: subtracts the stationary noise floor in each frequency band independently!
    if normalize:
        mean_band = np.mean(log_mel, axis=1, keepdims=True)
        std_band = np.std(log_mel, axis=1, keepdims=True) + 1e-6
        log_mel = (log_mel - mean_band) / std_band

    # Expand channel dimension: (1, 128, time_frames)
    spectrogram_tensor = np.expand_dims(log_mel, axis=0).astype(np.float32)
    return spectrogram_tensor

def load_and_preprocess_audio(
    file_path: str | Path,
    augment: bool = False,
    snr_db: float = None,
    noise_type_idx: str | int = None,
    seed: int = None
) -> tuple[np.ndarray, float]:
    """
    Loads raw audio, standardizes sampling to 16 kHz Mono, applies energy silence trimming,
    optionally mixes noise, and standardizes length.
    Returns: (audio_array, actual_snr)
    """
    file_path = Path(file_path)
    # Load audio
    audio, sr = librosa.load(str(file_path), sr=config.SAMPLE_RATE, mono=True)
    
    # Energy-based silence trimming
    trimmed_audio, _ = librosa.effects.trim(audio, top_db=config.TOP_DB_TRIM)
    if len(trimmed_audio) >= config.SAMPLE_RATE // 4: # at least 0.25 sec
        audio = trimmed_audio
        
    # Standardize length to 3.0s
    audio = standardize_audio_length(audio, config.TARGET_SAMPLES)
    
    actual_snr = 999.0 # clean indicator
    if augment:
        augmentor = get_augmentor()
        audio, actual_snr = augmentor.add_noise(audio, snr_db=snr_db, noise_type_idx=noise_type_idx, seed=seed)
        
    return audio, actual_snr

def process_file_to_tensor(
    file_path: str | Path,
    augment: bool = False,
    snr_db: float = None,
    noise_type_idx: str | int = None,
    seed: int = None
) -> tuple[torch.Tensor, int, int, float]:
    """
    End-to-end pipeline: Audio file -> Standardized Noisy/Clean Waveform -> (1, 128, 251) PyTorch Tensor.
    Returns: (tensor, label_id, actor_id, snr_db)
    """
    file_path = Path(file_path)
    label_id, actor_id = parse_ravdess_filename(file_path)
    audio, actual_snr = load_and_preprocess_audio(
        file_path, augment=augment, snr_db=snr_db,
        noise_type_idx=noise_type_idx, seed=seed
    )
    spec = extract_logmel_spectrogram(audio)
    tensor = torch.from_numpy(spec)
    return tensor, label_id, actor_id, actual_snr

if __name__ == "__main__":
    sample_files = list(config.RAW_DATA_DIR.glob("**/*.wav"))
    if not sample_files:
        print("No audio files found! Check dataset directory.")
    else:
        sample = sample_files[0]
        print(f"Testing feature extraction on: {sample.name}")
        t, label, actor, snr = process_file_to_tensor(sample, augment=True, snr_db=15.0)
        print(f"Feature extraction succeeded!")
        print(f"  Shape: {t.shape} (Channels, Mels, Time Frames)")
        print(f"  Emotion: '{config.ID_TO_LABEL[label]}' (ID: {label})")
        print(f"  Speaker Actor: {actor}")
        print(f"  Injected SNR: {snr:.1f} dB")

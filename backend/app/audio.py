"""Audio preprocessing. Mirrors ml/02_preprocess_split.py so the model sees the same features."""
import io

import librosa
import numpy as np


class AudioError(ValueError):
    """Raised when an uploaded file cannot be used for analysis."""


def load_channel0(data: bytes, sample_rate: int) -> np.ndarray:
    try:
        y, _ = librosa.load(io.BytesIO(data), sr=sample_rate, mono=False)
    except Exception as exc:
        raise AudioError("Could not read the audio. Please upload a valid WAV recording.") from exc
    # MIMII recordings are multi-channel; training used only the first microphone.
    return y[0] if y.ndim > 1 else y


def fix_length(y: np.ndarray, target_len: int) -> np.ndarray:
    if len(y) < target_len:
        return np.pad(y, (0, target_len - len(y)))
    return y[:target_len]


def log_mel(y: np.ndarray, cfg: dict) -> np.ndarray:
    mel = librosa.feature.melspectrogram(y=y, sr=cfg["sample_rate"], n_fft=cfg["n_fft"],
                                         hop_length=cfg["hop_length"], n_mels=cfg["n_mels"], power=2.0)
    return librosa.power_to_db(mel, ref=1.0).astype(np.float32)


def downsample_for_display(mel: np.ndarray, max_frames: int = 120) -> list[list[float]]:
    """Average neighbouring frames so the result page can draw the spectrogram cheaply."""
    step = max(1, mel.shape[1] // max_frames)
    frames = mel.shape[1] // step
    small = mel[:, : frames * step].reshape(mel.shape[0], frames, step).mean(axis=2)
    return np.round(small, 1).tolist()

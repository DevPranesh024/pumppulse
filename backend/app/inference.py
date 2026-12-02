"""Loads the trained checkpoint once and runs predictions on uploaded audio."""
import time
from pathlib import Path

import numpy as np
import torch

from . import audio
from .model_def import PumpCNN


class Predictor:
    def __init__(self, model_path: str):
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model_name = checkpoint["model_name"]
        self.cfg = checkpoint["config"]
        self.test_metrics = checkpoint.get("test_metrics", {})
        self.model = PumpCNN()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.target_len = int(self.cfg["sample_rate"] * self.cfg["clip_seconds"])

    def warm_up(self) -> None:
        """Run one dummy clip at startup so the first real upload is not slowed by library JIT compilation."""
        silence = np.zeros(self.target_len, dtype=np.float32)
        mel = audio.log_mel(silence, self.cfg)
        with torch.no_grad():
            self.model(torch.from_numpy((mel - self.cfg["mean"]) / self.cfg["std"]).unsqueeze(0).unsqueeze(0))

    def predict(self, data: bytes, min_seconds: float) -> dict:
        start = time.perf_counter()
        y = audio.load_channel0(data, self.cfg["sample_rate"])
        duration_s = len(y) / self.cfg["sample_rate"]
        if duration_s < min_seconds:
            raise audio.AudioError(f"Recording is too short ({duration_s:.1f} s). Upload at least {min_seconds:.0f} s.")

        mel = audio.log_mel(audio.fix_length(y, self.target_len), self.cfg)
        x = torch.from_numpy((mel - self.cfg["mean"]) / self.cfg["std"]).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            prob_abnormal = float(torch.sigmoid(self.model(x))[0])

        threshold = float(self.cfg["threshold"])
        return {
            "label": "abnormal" if prob_abnormal >= threshold else "normal",
            "prob_abnormal": prob_abnormal,
            "threshold": threshold,
            "duration_s": round(duration_s, 2),
            "processing_ms": round((time.perf_counter() - start) * 1000, 1),
            "spectrogram": audio.downsample_for_display(mel),
        }


predictor: Predictor | None = None
load_error: str | None = "Model is still loading, try again in a minute"


def load_predictor(model_path: str) -> None:
    global predictor, load_error
    if not Path(model_path).exists():
        load_error = f"Model file not found at {model_path}"
        return
    try:
        loaded = Predictor(model_path)
        loaded.warm_up()
        # Only publish the predictor once it is fully ready, so no request sees a half-loaded model.
        predictor, load_error = loaded, None
    except Exception as exc:  # report the problem through /api/health instead of crashing
        load_error = f"Failed to load model: {exc}"

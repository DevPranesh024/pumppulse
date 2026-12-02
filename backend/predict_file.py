"""Check the trained model on WAV files without starting the server.

Usage (from the backend folder):  python predict_file.py path/to/clip1.wav path/to/clip2.wav
"""
import sys

from app.config import MIN_AUDIO_SECONDS, MODEL_PATH
from app.inference import Predictor

if len(sys.argv) < 2:
    sys.exit(__doc__)

predictor = Predictor(MODEL_PATH)
print(f"Model: {predictor.model_name} | threshold: {predictor.cfg['threshold']}")
for path in sys.argv[1:]:
    with open(path, "rb") as f:
        r = predictor.predict(f.read(), MIN_AUDIO_SECONDS)
    print(f"{path}: {r['label'].upper():8s} P(abnormal)={r['prob_abnormal']:.4f}  ({r['processing_ms']} ms)")

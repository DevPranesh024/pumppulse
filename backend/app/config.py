"""Settings read from environment variables (with safe local defaults)."""
import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent

DATABASE_PATH = os.getenv("DATABASE_PATH", str(BACKEND_DIR / "pumppulse.db"))
MODEL_PATH = os.getenv("MODEL_PATH", str(BACKEND_DIR / "model" / "pumppulse_cnn.pt"))

# Change SECRET_KEY in production (any long random string).
SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-secret-change-me-in-production-0123456789")
TOKEN_HOURS = int(os.getenv("TOKEN_HOURS", "24"))

# Comma-separated list of frontend URLs allowed to call the API.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

LOAD_MODEL_IN_BACKGROUND = os.getenv("LOAD_MODEL_IN_BACKGROUND", "1") == "1"

MAX_UPLOAD_MB =float(os.getenv("MAX_UPLOAD_MB", "20"))
MIN_AUDIO_SECONDS = 1.0
ALLOWED_EXTENSIONS = {".wav"}

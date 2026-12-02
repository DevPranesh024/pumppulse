# Container for the PumpPulse API (used by Hugging Face Spaces; works on Render too).
FROM python:3.11-slim

# libsndfile is needed by soundfile/librosa to read WAV files
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user app ./app
COPY --chown=user model ./model

# SQLite file lives in /tmp/data (writable). Override DATABASE_PATH to use a persistent disk.
RUN mkdir -p /tmp/data
ENV DATABASE_PATH=/tmp/data/pumppulse.db PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]

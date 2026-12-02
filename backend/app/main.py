"""PumpPulse API. Run locally from the backend folder:  uvicorn app.main:app --reload"""
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import inference
from .config import CORS_ORIGINS, LOAD_MODEL_IN_BACKGROUND, MODEL_PATH
from .database import Base, engine
from .routers import alerts, auth, dashboard, predictions, pumps


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    if LOAD_MODEL_IN_BACKGROUND:
        # On slow hosts (Render free: 0.1 CPU) loading + warm-up takes minutes; open the port first
        # so the host sees the service as up. Uploads return 503 "still loading" until it finishes.
        threading.Thread(target=inference.load_predictor, args=(MODEL_PATH,), daemon=True).start()
    else:
        inference.load_predictor(MODEL_PATH)
    yield


app = FastAPI(title="PumpPulse API", version="1.0.0",
              description="Water pump anomaly detection from audio using a CNN on log-Mel spectrograms.",
              lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

for r in (auth.router, pumps.router, predictions.router, alerts.router, dashboard.router):
    app.include_router(r)


@app.get("/api/health", tags=["health"])
def health():
    p = inference.predictor
    return {
        "status": "ok",
        "model_loaded": p is not None,
        "model_error": inference.load_error,
        "model_name": p.model_name if p else None,
        "threshold": p.cfg["threshold"] if p else None,
        "test_metrics": p.test_metrics if p else None,
    }

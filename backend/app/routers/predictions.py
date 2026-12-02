from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import inference
from ..audio import AudioError
from ..config import ALLOWED_EXTENSIONS, MAX_UPLOAD_MB, MIN_AUDIO_SECONDS
from ..database import get_db
from ..db_models import Alert, Prediction, Pump, User
from ..schemas import PredictionOut, PredictionResult
from ..security import get_current_user
from .pumps import get_owned_pump

router = APIRouter(prefix="/api/predictions", tags=["predictions"])


def prediction_to_out(p: Prediction) -> PredictionOut:
    confidence = p.prob_abnormal if p.label == "abnormal" else 1 - p.prob_abnormal
    return PredictionOut(
        id=p.id, pump_id=p.pump_id, pump_name=p.pump.name, filename=p.filename, label=p.label,
        prob_abnormal=round(p.prob_abnormal, 4), confidence=round(confidence, 4), threshold=p.threshold,
        duration_s=p.duration_s, processing_ms=p.processing_ms, model_name=p.model_name, created_at=p.created_at,
    )


@router.post("", response_model=PredictionResult, status_code=status.HTTP_201_CREATED)
async def create_prediction(
    pump_id: int = Form(...),
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    pump = get_owned_pump(pump_id, user, db)
    if inference.predictor is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, inference.load_error or "Model is not loaded")

    filename = Path(file.filename or "recording.wav").name
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only .wav files are supported")
    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The uploaded file is empty")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File is larger than {MAX_UPLOAD_MB:.0f} MB")

    try:
        result = inference.predictor.predict(data, MIN_AUDIO_SECONDS)
    except AudioError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))

    prediction = Prediction(
        pump_id=pump.id, filename=filename, label=result["label"], prob_abnormal=result["prob_abnormal"],
        threshold=result["threshold"], duration_s=result["duration_s"], processing_ms=result["processing_ms"],
        model_name=inference.predictor.model_name,
    )
    db.add(prediction)
    db.flush()

    alert_created = False
    if result["label"] == "abnormal":
        severity = "high" if result["prob_abnormal"] >= 0.9 else "medium"
        db.add(Alert(
            pump_id=pump.id, prediction_id=prediction.id, severity=severity,
            message=(f"Abnormal sound detected on '{pump.name}' ({pump.location}) "
                     f"with {result['prob_abnormal'] * 100:.1f}% anomaly probability. Schedule an inspection."),
        ))
        alert_created = True
    db.commit()
    db.refresh(prediction)

    return PredictionResult(**prediction_to_out(prediction).model_dump(),
                            alert_created=alert_created, spectrogram=result["spectrogram"])


@router.get("", response_model=list[PredictionOut])
def list_predictions(pump_id: int | None = None, user: User = Depends(get_current_user),
                     db: Session = Depends(get_db)):
    query = select(Prediction).join(Pump).where(Pump.user_id == user.id)
    if pump_id is not None:
        query = query.where(Prediction.pump_id == pump_id)
    return [prediction_to_out(p) for p in db.scalars(query.order_by(Prediction.created_at.desc())).all()]


@router.get("/{prediction_id}", response_model=PredictionOut)
def get_prediction(prediction_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    p = db.get(Prediction, prediction_id)
    if p is None or p.pump.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Prediction not found")
    return prediction_to_out(p)

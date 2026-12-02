from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..db_models import Alert, Prediction, Pump, User
from ..security import get_current_user
from .predictions import prediction_to_out

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("")
def dashboard(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    pumps = db.scalars(select(Pump).where(Pump.user_id == user.id).order_by(Pump.name)).all()
    pump_ids = [p.id for p in pumps]

    def count(query):
        return db.scalar(query) or 0

    total = count(select(func.count(Prediction.id)).where(Prediction.pump_id.in_(pump_ids)))
    abnormal = count(select(func.count(Prediction.id))
                     .where(Prediction.pump_id.in_(pump_ids), Prediction.label == "abnormal"))
    open_alerts = count(select(func.count(Alert.id))
                        .where(Alert.pump_id.in_(pump_ids), Alert.status == "open"))

    pump_status = []
    for pump in pumps:
        latest = db.scalars(select(Prediction).where(Prediction.pump_id == pump.id)
                            .order_by(Prediction.created_at.desc()).limit(1)).first()
        pump_status.append({
            "pump_id": pump.id, "name": pump.name, "location": pump.location,
            "analyses": len(pump.predictions),
            "open_alerts": sum(1 for a in pump.alerts if a.status == "open"),
            "latest": prediction_to_out(latest) if latest else None,
        })

    recent = db.scalars(select(Prediction).where(Prediction.pump_id.in_(pump_ids))
                        .order_by(Prediction.created_at.desc()).limit(5)).all()
    return {
        "total_pumps": len(pumps),
        "total_analyses": total,
        "normal_count": total - abnormal,
        "abnormal_count": abnormal,
        "open_alerts": open_alerts,
        "pumps": pump_status,
        "recent": [prediction_to_out(p) for p in recent],
    }

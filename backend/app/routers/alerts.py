from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..db_models import Alert, Pump, User
from ..schemas import AlertOut
from ..security import get_current_user

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


def alert_to_out(a: Alert) -> AlertOut:
    return AlertOut(id=a.id, pump_id=a.pump_id, pump_name=a.pump.name, prediction_id=a.prediction_id,
                    severity=a.severity, message=a.message, status=a.status,
                    created_at=a.created_at, resolved_at=a.resolved_at)


@router.get("", response_model=list[AlertOut])
def list_alerts(status_filter: str | None = Query(None, alias="status"), user: User = Depends(get_current_user),
                db: Session = Depends(get_db)):
    query = select(Alert).join(Pump).where(Pump.user_id == user.id)
    if status_filter in ("open", "resolved"):
        query = query.where(Alert.status == status_filter)
    return [alert_to_out(a) for a in db.scalars(query.order_by(Alert.created_at.desc())).all()]


@router.patch("/{alert_id}/resolve", response_model=AlertOut)
def resolve_alert(alert_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    alert = db.get(Alert, alert_id)
    if alert is None or alert.pump.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Alert not found")
    alert.status = "resolved"
    alert.resolved_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(alert)
    return alert_to_out(alert)

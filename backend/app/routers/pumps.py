from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..db_models import Pump, User
from ..schemas import PumpIn, PumpOut
from ..security import get_current_user

router = APIRouter(prefix="/api/pumps", tags=["pumps"])


def get_owned_pump(pump_id: int, user: User, db: Session) -> Pump:
    pump = db.get(Pump, pump_id)
    if pump is None or pump.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Pump not found")
    return pump


@router.post("", response_model=PumpOut, status_code=status.HTTP_201_CREATED)
def create_pump(body: PumpIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    pump = Pump(user_id=user.id, **body.model_dump())
    db.add(pump)
    db.commit()
    db.refresh(pump)
    return pump


@router.get("", response_model=list[PumpOut])
def list_pumps(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return db.scalars(select(Pump).where(Pump.user_id == user.id).order_by(Pump.created_at.desc())).all()


@router.get("/{pump_id}", response_model=PumpOut)
def get_pump(pump_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return get_owned_pump(pump_id, user, db)


@router.delete("/{pump_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_pump(pump_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    db.delete(get_owned_pump(pump_id, user, db))
    db.commit()

"""Database tables: users, pumps, predictions, alerts."""
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    pumps: Mapped[list["Pump"]] = relationship(back_populates="owner", cascade="all, delete-orphan")


class Pump(Base):
    __tablename__ = "pumps"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    location: Mapped[str] = mapped_column(String(200))
    pump_type: Mapped[str] = mapped_column(String(100), default="Centrifugal")
    power_hp: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    owner: Mapped[User] = relationship(back_populates="pumps")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="pump", cascade="all, delete-orphan")
    alerts: Mapped[list["Alert"]] = relationship(back_populates="pump", cascade="all, delete-orphan")


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pump_id: Mapped[int] = mapped_column(ForeignKey("pumps.id"), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    label: Mapped[str] = mapped_column(String(20))  # "normal" or "abnormal"
    prob_abnormal: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    duration_s: Mapped[float] = mapped_column(Float)
    processing_ms: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    pump: Mapped[Pump] = relationship(back_populates="predictions")


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pump_id: Mapped[int] = mapped_column(ForeignKey("pumps.id"), index=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"))
    severity: Mapped[str] = mapped_column(String(20))  # "medium" or "high"
    message: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="open")  # "open" or "resolved"
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    pump: Mapped[Pump] = relationship(back_populates="alerts")

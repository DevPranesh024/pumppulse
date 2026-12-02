"""Request and response shapes for the API."""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RegisterIn(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: str = Field(min_length=5, max_length=200)
    password: str = Field(min_length=6, max_length=100)

    @field_validator("email")
    @classmethod
    def check_email(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("Enter a valid email address")
        return v


class LoginIn(BaseModel):
    email: str
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    email: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class PumpIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    location: str = Field(min_length=1, max_length=200)
    pump_type: str = Field(default="Centrifugal", max_length=100)
    power_hp: float | None = Field(default=None, gt=0, le=1000)
    notes: str | None = Field(default=None, max_length=1000)


class PumpOut(PumpIn):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    pump_id: int
    pump_name: str
    filename: str
    label: str
    prob_abnormal: float
    confidence: float
    threshold: float
    duration_s: float
    processing_ms: float
    model_name: str
    created_at: datetime


class PredictionResult(PredictionOut):
    alert_created: bool
    spectrogram: list[list[float]]  # downsampled log-Mel values for the chart on the result page


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    pump_id: int
    pump_name: str
    prediction_id: int
    severity: str
    message: str
    status: str
    created_at: datetime
    resolved_at: datetime | None

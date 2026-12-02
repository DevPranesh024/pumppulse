"""API tests. Run from the backend folder:  python -m pytest -v

These tests check the API plumbing (auth, validation, database, alerts) using a model with
RANDOM, UNTRAINED weights saved to a temporary folder. Its predictions mean nothing and are never
shown to users. Its threshold is 0.0, so every upload is labelled abnormal, which lets us test
alert creation deterministically. Real accuracy comes only from the trained checkpoint.
"""
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

TMP = Path(tempfile.mkdtemp())
os.environ["DATABASE_PATH"] = str(TMP / "test.db")
os.environ["MODEL_PATH"] = str(TMP / "untrained_test_model.pt")
os.environ["LOAD_MODEL_IN_BACKGROUND"] = "0"  # tests need the model ready before the first request
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model_def import PumpCNN  # noqa: E402

torch.save({
    "model_name": "PumpCNN-untrained-test",
    "state_dict": PumpCNN().state_dict(),
    "config": {"sample_rate": 16000, "n_fft": 1024, "hop_length": 512, "n_mels": 64,
               "clip_seconds": 10.0, "mean": -40.0, "std": 20.0, "threshold": 0.0},
}, os.environ["MODEL_PATH"])

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


def make_wav(seconds=10.0, channels=8, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    signal = 0.1 * np.sin(2 * np.pi * 120 * t) + 0.01 * np.random.default_rng(0).standard_normal(len(t))
    buf = io.BytesIO()
    sf.write(buf, np.tile(signal[:, None], (1, channels)).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def auth(client):
    r = client.post("/api/auth/register", json={"name": "Test User", "email": "test@example.com", "password": "secret123"})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(scope="module")
def pump_id(client, auth):
    r = client.post("/api/pumps", headers=auth, json={"name": "Hostel Block A", "location": "Roof tank", "power_hp": 2})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_health_reports_model_loaded(client):
    body = client.get("/api/health").json()
    assert body["model_loaded"] is True
    assert body["model_name"] == "PumpCNN-untrained-test"


def test_duplicate_register_and_bad_login(client, auth):
    r = client.post("/api/auth/register", json={"name": "Test User", "email": "test@example.com", "password": "secret123"})
    assert r.status_code == 409
    assert client.post("/api/auth/login", json={"email": "test@example.com", "password": "wrong"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "TEST@example.com", "password": "secret123"}).status_code == 200


def test_requires_login(client):
    assert client.get("/api/pumps").status_code == 401
    assert client.get("/api/pumps", headers={"Authorization": "Bearer nonsense"}).status_code == 401


def test_pump_list(client, auth, pump_id):
    pumps = client.get("/api/pumps", headers=auth).json()
    assert [p["id"] for p in pumps] == [pump_id]


def test_upload_validation(client, auth, pump_id):
    def upload(name, data):
        return client.post("/api/predictions", headers=auth, data={"pump_id": pump_id},
                           files={"file": (name, data, "audio/wav")})
    assert upload("notes.txt", b"hello").status_code == 400
    assert upload("empty.wav", b"").status_code == 400
    assert upload("broken.wav", b"not really a wav file").status_code == 400
    assert upload("short.wav", make_wav(seconds=0.5)).status_code == 400
    r = client.post("/api/predictions", headers=auth, data={"pump_id": 9999},
                    files={"file": ("a.wav", make_wav(), "audio/wav")})
    assert r.status_code == 404


def test_prediction_saved_with_alert_and_history(client, auth, pump_id):
    r = client.post("/api/predictions", headers=auth, data={"pump_id": pump_id},
                    files={"file": ("pump.wav", make_wav(), "audio/wav")})
    assert r.status_code == 201, r.text
    result = r.json()
    assert result["label"] == "abnormal"  # threshold 0.0 in the test model
    assert 0.0 <= result["prob_abnormal"] <= 1.0
    assert result["alert_created"] is True
    assert len(result["spectrogram"]) == 64

    history = client.get("/api/predictions", headers=auth).json()
    assert history[0]["id"] == result["id"]

    alerts = client.get("/api/alerts?status=open", headers=auth).json()
    assert alerts[0]["prediction_id"] == result["id"]
    resolved = client.patch(f"/api/alerts/{alerts[0]['id']}/resolve", headers=auth).json()
    assert resolved["status"] == "resolved"

    dash = client.get("/api/dashboard", headers=auth).json()
    assert dash["total_analyses"] == 1 and dash["abnormal_count"] == 1 and dash["open_alerts"] == 0


def test_other_users_cannot_see_data(client, pump_id):
    r = client.post("/api/auth/register", json={"name": "Other", "email": "other@example.com", "password": "secret123"})
    other = {"Authorization": f"Bearer {r.json()['access_token']}"}
    assert client.get(f"/api/pumps/{pump_id}", headers=other).status_code == 404
    assert client.get("/api/predictions", headers=other).json() == []

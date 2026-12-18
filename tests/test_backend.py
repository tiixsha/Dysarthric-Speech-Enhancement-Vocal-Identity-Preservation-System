"""Integration tests for FastAPI backend endpoints, storage, cache, and alerts."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app import create_app
from common.interfaces import EMERGENCY_CLASSES, IntentResult
from pipeline.orchestrator import SpeechEnhancementPipeline


def _make_wav_b64(duration_s: float = 0.5, sr: int = 16000) -> str:
    t = np.linspace(
        0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32
    )
    audio = 0.2 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    buf = io.BytesIO()
    sf.write(
        buf, (audio * 32767.0).astype(np.int16), sr, format="WAV", subtype="PCM_16"
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _EmergencyStubClassifier:
    def classify(self, mfcc: np.ndarray) -> IntentResult:
        probs = dict.fromkeys(EMERGENCY_CLASSES, 0.0)
        probs["Help"] = 0.96
        return IntentResult(
            predicted_class="Help",
            confidence=0.96,
            is_emergency=True,
            probabilities=probs,
        )


def test_backend_enroll_enhance_history_and_alerts(tmp_path: Path):
    pipe = SpeechEnhancementPipeline(
        classifier=_EmergencyStubClassifier(), device="cpu"
    )
    app = create_app(pipeline=pipe, db_path=tmp_path / "test.db")
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    # Register user + caregiver
    r_cg = client.post(
        "/caregivers",
        json={
            "user_id": "u1",
            "name": "Caregiver One",
            "phone": "+9779800000000",
            "fcm_token": "tok_123",
        },
    )
    assert r_cg.status_code == 200

    # Enroll speaker
    wav_b64 = _make_wav_b64()
    r_enroll = client.post(
        "/enroll",
        json={"user_id": "u1", "name": "Test Speaker", "audio_b64_list": [wav_b64]},
    )
    assert r_enroll.status_code == 200
    assert r_enroll.json()["embedding_dim"] == 192

    # Enhance audio -> triggers emergency alert (dry_run since keys not set)
    r_enh = client.post("/enhance", json={"user_id": "u1", "audio_b64": wav_b64})
    assert r_enh.status_code == 200
    body = r_enh.json()
    assert body["intent"]["predicted_class"] == "Help"
    assert body["intent"]["is_emergency"] is True
    assert len(body["alerts"]) == 2
    assert {a["channel"] for a in body["alerts"]} == {"fcm", "twilio_sms"}

    # History contains 1 session + 2 alerts
    r_hist = client.get("/history", params={"user_id": "u1"})
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert len(hist["sessions"]) == 1
    assert len(hist["alerts"]) == 2

    # Test alert endpoint
    r_test = client.post("/alerts/test", json={"user_id": "u1"})
    assert r_test.status_code == 200
    assert len(r_test.json()["alerts"]) == 2


def test_backend_websocket_stream(tmp_path: Path):
    app = create_app(db_path=tmp_path / "ws.db")
    client = TestClient(app)

    t = np.linspace(0, 0.4, 6400, endpoint=False, dtype=np.float32)
    pcm16 = (0.2 * np.sin(2 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)

    with client.websocket_connect("/stream?user_id=u_ws") as ws:
        ws.send_bytes(pcm16.tobytes())
        resp = json.loads(ws.receive_text())
        assert resp["type"] == "enhanced"
        assert resp["intent"] == "none"
        assert resp["is_emergency"] is False
        assert "enhanced_audio_b64" in resp

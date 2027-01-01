"""Integration tests for FastAPI backend endpoints, storage, cache, and alerts."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from asr_resynthesis.pipeline import RecognizeAndResynthesize
from backend.app import create_app
from backend.storage import BackendStore
from common.audio import load_audio_16k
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


def _enroll(client: TestClient, clips: list[str], user_id: str = "u1"):
    return client.post("/enroll", json={"user_id": user_id, "audio_b64_list": clips})


def test_enroll_saves_voice_sample(tmp_path: Path):
    client = TestClient(create_app(db_path=tmp_path / "v.db"))
    store = BackendStore(tmp_path / "v.db")
    assert store.get_voice_sample("u1") is None

    # Too short to copy a voice from: kept, but not offered for use.
    body = _enroll(client, [_make_wav_b64(2.0)]).json()
    assert body["voice_seconds"] == 2.0
    assert body["voice_ready"] is False
    assert store.get_voice_sample("u1") is None

    # Enrolling again replaces it, and clips are joined.
    body = _enroll(client, [_make_wav_b64(3.0), _make_wav_b64(3.0, sr=44100)]).json()
    assert body["voice_ready"] is True
    assert len(load_audio_16k(store.get_voice_sample("u1"))) == 6 * 16000
    assert store.get_voice_sample("someone_else") is None

    # Only 30 s is kept, and no partial files are left behind.
    assert _enroll(client, [_make_wav_b64(20.0)] * 2).json()["voice_seconds"] == 30.0
    assert len(list((tmp_path / "voices").iterdir())) == 1


def test_voice_sample_stays_in_its_folder(tmp_path: Path):
    client = TestClient(create_app(db_path=tmp_path / "db" / "v.db"))
    assert _enroll(client, [_make_wav_b64(6.0)], "../../evil").status_code == 200
    files = list(tmp_path.rglob("*.wav"))
    assert [p.parent for p in files] == [tmp_path / "db" / "voices"]


@pytest.mark.parametrize("bad", ["not audio", "silent"])
def test_unusable_enrolment_changes_nothing(tmp_path: Path, bad: str):
    client = TestClient(create_app(db_path=tmp_path / "v.db"))
    store = BackendStore(tmp_path / "v.db")
    _enroll(client, [_make_wav_b64(6.0)])
    voice = store.get_voice_sample("u1").read_bytes()
    embedding = store.get_embedding("u1")

    if bad == "silent":
        buf = io.BytesIO()
        sf.write(buf, np.zeros(96000, dtype=np.int16), 16000, format="WAV")
        clips = [base64.b64encode(buf.getvalue()).decode("ascii")]
    else:
        clips = [_make_wav_b64(6.0), base64.b64encode(b"nope").decode("ascii")]
    assert _enroll(client, clips).status_code == 400
    assert store.get_voice_sample("u1").read_bytes() == voice
    np.testing.assert_array_equal(store.get_embedding("u1"), embedding)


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


class _FakeWhisper:
    min_confidence = -0.35

    def __init__(self, text: str = "help me", confidence: float = -0.1) -> None:
        self.text, self.confidence = text, confidence

    def transcribe_scored(self, audio, sr):
        return self.text, self.confidence


class _FakeYourTTS:
    """Speaks 0.25 s of a constant level and remembers whose voice it was given."""

    voice = None

    def synthesize(self, text, reference_wav):
        self.voice = Path(reference_wav)
        return np.full(4000, 0.5, dtype=np.float32)


class _AlwaysEmergency:
    """Remembers how long the audio it classified was, in Mel frames."""

    frames = 0

    def classify(self, mfcc):
        self.frames = mfcc.shape[1]
        return _EmergencyStubClassifier().classify(mfcc)


class _HelpInText:
    def classify(self, text):
        return IntentResult(
            predicted_class="Help" if "help" in text else "none",
            confidence=0.9,
            is_emergency="help" in text,
        )


def _resynthesis_client(tmp_path: Path, whisper: _FakeWhisper, text_classifier=None):
    tts, classifier = _FakeYourTTS(), _AlwaysEmergency()
    pipe = SpeechEnhancementPipeline(
        classifier=classifier,
        resynthesizer=RecognizeAndResynthesize(whisper, tts),
        text_classifier=text_classifier,
    )
    app = create_app(pipeline=pipe, db_path=tmp_path / "r.db")
    return TestClient(app), tts, classifier


def _samples(body: dict) -> int:
    return len(sf.read(io.BytesIO(base64.b64decode(body["enhanced_audio_b64"])))[0])


def test_enhance_speaks_in_the_enrolled_voice(tmp_path: Path):
    client, tts, classifier = _resynthesis_client(tmp_path, _FakeWhisper())
    _enroll(client, [_make_wav_b64(6.0)])
    body = client.post(
        "/enhance", json={"user_id": "u1", "audio_b64": _make_wav_b64(2.0)}
    ).json()
    assert body["status"] == "restored"
    assert body["transcript"] == "help me"
    assert body["transcript_confidence"] == -0.1
    assert _samples(body) == 4000
    assert tts.voice == BackendStore(tmp_path / "r.db").get_voice_sample("u1")
    assert classifier.frames > 100  # the 2 s original, never the restored speech


@pytest.mark.parametrize(
    "whisper, enrolled_seconds, status",
    [
        (_FakeWhisper(confidence=-0.9), 6.0, "unsure"),
        (_FakeWhisper("", float("-inf")), 6.0, "unsure"),
        (_FakeWhisper(), 2.0, "no_voice"),
        (_FakeWhisper(), None, "no_voice"),
    ],
)
def test_original_is_returned_and_still_raises_alerts(
    tmp_path: Path, whisper, enrolled_seconds, status
):
    client, tts, classifier = _resynthesis_client(tmp_path, whisper)
    if enrolled_seconds:
        _enroll(client, [_make_wav_b64(enrolled_seconds)])
    client.post("/caregivers", json={"user_id": "u1", "name": "C", "phone": "+1"})
    body = client.post(
        "/enhance", json={"user_id": "u1", "audio_b64": _make_wav_b64(2.0)}
    ).json()
    assert body["status"] == status
    assert tts.voice is None
    assert _samples(body) == 32000
    assert classifier.frames > 100  # classified the 2 s original
    assert body["alerts"]


@pytest.mark.parametrize(
    "text, confidence, intent, audio_checked",
    [
        ("help me", -0.1, "Help", False),
        ("good morning", -0.1, "none", False),  # trusted text decides alone
        ("help me", -0.9, "Help", False),
        ("good morning", -0.9, "Help", True),  # unsure, and the audio raised it
    ],
)
def test_text_decides_and_audio_backs_it_up(
    tmp_path: Path, text, confidence, intent, audio_checked
):
    client, _, audio_classifier = _resynthesis_client(
        tmp_path, _FakeWhisper(text, confidence), _HelpInText()
    )
    body = client.post("/enhance", json={"audio_b64": _make_wav_b64(2.0)}).json()
    assert body["intent"]["predicted_class"] == intent
    assert (audio_classifier.frames > 0) is audio_checked


def test_unusable_recordings_are_reported(tmp_path: Path):
    client, _, _ = _resynthesis_client(tmp_path, _FakeWhisper())
    long = client.post("/enhance", json={"audio_b64": _make_wav_b64(31.0)})
    assert long.status_code == 400
    assert "30 s" in long.json()["detail"]

    # A bad chunk is reported and the stream stays open.
    with client.websocket_connect("/stream?user_id=u1") as ws:
        ws.send_bytes(np.zeros(16000, dtype=np.int16).tobytes())
        assert json.loads(ws.receive_text())["type"] == "error"
        ws.send_bytes(np.full(16000, 3000, dtype=np.int16).tobytes())
        assert json.loads(ws.receive_text())["status"] == "no_voice"

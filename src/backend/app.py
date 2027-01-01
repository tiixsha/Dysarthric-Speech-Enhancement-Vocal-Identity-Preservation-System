"""FastAPI service: enrollment, speech enhancement, WebSocket streaming, history, alerts."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.alerts import AlertDispatcher
from backend.storage import BackendStore, EmbeddingCache
from common.audio import (
    MIN_VOICE_SECONDS,
    TARGET_SAMPLE_RATE,
    float32_to_int16,
    join_speech,
    resample_16k,
    to_mono,
)
from common.config import PATHS
from common.interfaces import PipelineResult, UnusableAudioError
from pipeline.orchestrator import SpeechEnhancementPipeline


class UserCreateRequest(BaseModel):
    user_id: str
    name: str


class CaregiverCreateRequest(BaseModel):
    user_id: str
    name: str
    phone: str | None = None
    fcm_token: str | None = None


class EnrollRequest(BaseModel):
    user_id: str
    name: str | None = None
    audio_b64_list: list[str] = Field(..., min_length=1)


class EnhanceRequest(BaseModel):
    user_id: str = "anonymous"
    audio_b64: str


class AlertTestRequest(BaseModel):
    user_id: str
    intent_class: str = "Help"
    confidence: float = 0.99


def _decode_wav_b64(b64_str: str) -> tuple[np.ndarray, int]:
    raw_bytes = base64.b64decode(b64_str)
    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    return resample_16k(to_mono(audio), int(sr), TARGET_SAMPLE_RATE), TARGET_SAMPLE_RATE


def _encode_wav_b64(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
    buf = io.BytesIO()
    sf.write(buf, float32_to_int16(audio), sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_default_pipeline() -> SpeechEnhancementPipeline:
    """Load real ECAPA, Whisper, YourTTS and BiLSTM models when DYSARTHRIA_LOAD_MODELS=1."""
    if os.environ.get("DYSARTHRIA_LOAD_MODELS") != "1":
        return SpeechEnhancementPipeline(device="cpu")

    from asr_resynthesis.pipeline import RecognizeAndResynthesize
    from common.speaker import ECAPASpeakerEncoder
    from intent_classifier.model import BiLSTMIntentClassifier
    from intent_classifier.text_model import TextIntentClassifier

    encoder = ECAPASpeakerEncoder(
        pretrained_dir=PATHS.ecapa_pretrained_dir,
        checkpoint_path=PATHS.ecapa_checkpoint_path,
    )
    classifier = BiLSTMIntentClassifier(
        checkpoint_path=PATHS.intent_checkpoint_path,
        device=encoder.device,
    )
    return SpeechEnhancementPipeline(
        speaker_encoder=encoder,
        classifier=classifier,
        device=encoder.device,
        resynthesizer=RecognizeAndResynthesize(),
        text_classifier=TextIntentClassifier(device=encoder.device),
    )


def _restoration_fields(res: PipelineResult) -> dict[str, object]:
    """What the app needs to know about the audio; see `RestoreStatus`."""
    return {
        "status": res.status,
        "transcript": res.transcript,
        "transcript_confidence": res.transcript_confidence,
    }


def create_app(
    pipeline: SpeechEnhancementPipeline | None = None,
    db_path: str | Path = PATHS.backend_db_path,
    redis_url: str | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Dysarthric Speech Enhancement & Vocal Identity Preservation API",
        version="0.1.0",
    )
    store = BackendStore(db_path)
    cache = EmbeddingCache(redis_url=redis_url or os.environ.get("REDIS_URL"))
    dispatcher = AlertDispatcher(store)
    pipe = pipeline or _build_default_pipeline()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/users")
    def create_user(req: UserCreateRequest) -> dict[str, str]:
        store.upsert_user(req.user_id, req.name)
        return {"user_id": req.user_id, "name": req.name}

    @app.post("/caregivers")
    def add_caregiver(req: CaregiverCreateRequest) -> dict[str, object]:
        cg_id = store.add_caregiver(req.user_id, req.name, req.phone, req.fcm_token)
        return {"caregiver_id": cg_id, "user_id": req.user_id, "name": req.name}

    @app.post("/enroll")
    def enroll_speaker(req: EnrollRequest) -> dict[str, object]:
        try:
            clips = [_decode_wav_b64(b64)[0] for b64 in req.audio_b64_list]
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid audio: {exc}"
            ) from exc
        clips = [clip for clip in clips if np.any(clip)]
        if not clips:
            raise HTTPException(
                status_code=400, detail="The recordings are empty or silent."
            )

        if req.name:
            store.upsert_user(req.user_id, req.name)
        embeddings = [
            pipe.speaker_encoder.encode(clip, TARGET_SAMPLE_RATE) for clip in clips
        ]

        mean_emb = np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_emb))
        if norm > 0:
            mean_emb = mean_emb / norm

        store.save_embedding(req.user_id, mean_emb)
        cache.set(req.user_id, mean_emb)

        voice = join_speech(clips)
        store.save_voice_sample(req.user_id, voice)
        voice_seconds = len(voice) / TARGET_SAMPLE_RATE
        return {
            "user_id": req.user_id,
            "num_utterances": len(embeddings),
            "embedding_dim": int(mean_emb.shape[0]),
            "voice_seconds": round(voice_seconds, 1),
            # False: too little speech to copy the voice, so ask for more recordings.
            "voice_ready": voice_seconds >= MIN_VOICE_SECONDS,
        }

    def _get_cached_embedding(user_id: str) -> np.ndarray | None:
        emb = cache.get(user_id)
        if emb is not None:
            return emb
        emb = store.get_embedding(user_id)
        if emb is not None:
            cache.set(user_id, emb)
        return emb

    @app.post("/enhance")
    def enhance_audio(req: EnhanceRequest) -> dict[str, object]:
        try:
            wav, sr = _decode_wav_b64(req.audio_b64)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid audio: {exc}"
            ) from exc

        speaker_emb = _get_cached_embedding(req.user_id)
        try:
            res = pipe.run(
                wav,
                sr,
                speaker_embedding=speaker_emb,
                voice_sample=store.get_voice_sample(req.user_id),
            )
        except UnusableAudioError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if speaker_emb is None:
            store.save_embedding(req.user_id, res.speaker_embedding)
            cache.set(req.user_id, res.speaker_embedding)

        dur_s = float(len(wav) / sr)
        store.log_session(
            user_id=req.user_id,
            duration_s=dur_s,
            predicted_intent=res.intent.predicted_class,
            confidence=res.intent.confidence,
            is_emergency=res.intent.is_emergency,
            latency_ms=res.timings_ms["total"],
        )

        alerts_sent: list[dict[str, object]] = []
        if res.intent.is_emergency:
            alerts_sent = dispatcher.dispatch_emergency(
                req.user_id, res.intent.predicted_class, res.intent.confidence
            )

        return {
            "user_id": req.user_id,
            **_restoration_fields(res),
            "enhanced_audio_b64": _encode_wav_b64(res.enhanced_audio, res.sample_rate),
            "sample_rate": res.sample_rate,
            "intent": {
                "predicted_class": res.intent.predicted_class,
                "confidence": res.intent.confidence,
                "is_emergency": res.intent.is_emergency,
                "probabilities": res.intent.probabilities,
            },
            "timings_ms": res.timings_ms,
            "alerts": alerts_sent,
        }

    @app.get("/history")
    def get_history(user_id: str, limit: int = 50) -> dict[str, object]:
        return {"user_id": user_id, **store.get_history(user_id, limit=limit)}

    @app.post("/alerts/test")
    def test_alert(req: AlertTestRequest) -> dict[str, object]:
        results = dispatcher.dispatch_emergency(
            req.user_id, req.intent_class, req.confidence
        )
        return {"user_id": req.user_id, "alerts": results}

    @app.websocket("/stream")
    async def websocket_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        user_id = websocket.query_params.get("user_id", "anonymous")
        try:
            while True:
                msg = await websocket.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    pcm16 = np.frombuffer(msg["bytes"], dtype=np.int16)
                    wav = pcm16.astype(np.float32) / 32768.0
                    emb = _get_cached_embedding(user_id)
                    try:
                        # In a thread, so other requests are not held up meanwhile.
                        res = await run_in_threadpool(
                            pipe.run,
                            wav,
                            TARGET_SAMPLE_RATE,
                            speaker_embedding=emb,
                            voice_sample=store.get_voice_sample(user_id),
                        )
                    except UnusableAudioError as exc:
                        await websocket.send_text(
                            json.dumps({"type": "error", "detail": str(exc)})
                        )
                        continue
                    alerts = []
                    if res.intent.is_emergency:
                        alerts = dispatcher.dispatch_emergency(
                            user_id, res.intent.predicted_class, res.intent.confidence
                        )
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "enhanced",
                                **_restoration_fields(res),
                                "enhanced_audio_b64": _encode_wav_b64(
                                    res.enhanced_audio, res.sample_rate
                                ),
                                "intent": res.intent.predicted_class,
                                "is_emergency": res.intent.is_emergency,
                                "timings_ms": res.timings_ms,
                                "alerts": alerts,
                            }
                        )
                    )
                elif msg.get("type") == "websocket.disconnect":
                    break
        except WebSocketDisconnect:
            pass

    return app


app = create_app()

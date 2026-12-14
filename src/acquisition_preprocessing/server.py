"""
server.py

Audio front-end server (P1 + P2, combined).

Converts raw microphone input into a clean, segmented signal before it
reaches the ECAPA-TDNN identity encoder and the Conformer restoration
model.

    P1 - Audio Acquisition
        MEMS mic -> ADC -> 16-bit PCM @ 16kHz -> WebRTC VAD -> ring-
        buffer/hangover segmenter -> closed utterance -> post-close
        quality gate.

    P2 - Audio Preprocessing
        Runs on every utterance P1 accepts:
          1. DC offset removal
          2. Pre-emphasis
          3. Loudness normalization (BS.1770 / LUFS)
          4. RNNoise (48kHz round-trip), confidence-weighted blend
          5. Wiener filter, gain-floored
          6. Final loudness re-normalization

Every WAV on disk and every "utterance_saved" websocket message is the
P2-processed signal. The raw P1-only version is kept in
captured_utterances/raw/ for debugging. Rejected utterances are moved
to captured_utterances/rejected/ instead of being deleted.
"""

import asyncio
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf
import webrtcvad
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from scipy.signal import resample_poly

from acquisition_preprocessing.preprocessing import PIPELINE_SAMPLE_RATE, run_pipeline

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

# Pipeline sample rate, shared by P1 and P2.
TARGET_SR = PIPELINE_SAMPLE_RATE

# webrtcvad only accepts 10/20/30ms frames.
FRAME_MS = 30
FRAME_SAMPLES = int(TARGET_SR * FRAME_MS / 1000)  # 480 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # 16-bit -> 2 bytes/sample

# VAD aggressiveness for the live trigger (0 = most permissive, 3 = most strict).
VAD_MODE = 1

# Fraction of the trigger window that must be voiced to flip silence -> triggered.
TRIGGER_RATIO = 0.5

# Sustained silence (ms) required to close an utterance once triggered.
PADDING_MS = 300
NUM_PADDING_FRAMES = max(1, int(PADDING_MS / FRAME_MS))

# Window size used to decide when to flip to triggered.
NUM_TRIGGER_FRAMES = NUM_PADDING_FRAMES

# Rolling buffer of raw audio (every frame, regardless of VAD label) held
# for the last PRE_ROLL_MS. Flushed into the utterance on trigger.
PRE_ROLL_MS = 500
NUM_PRE_ROLL_FRAMES = max(1, int(PRE_ROLL_MS / FRAME_MS))

# Stricter VAD pass run once over a closed utterance to filter out noise
# blips that slipped past the live trigger.
QUALITY_VAD_MODE = 2

# Minimum fraction of frames in a closed utterance that must be voiced
# to pass the quality gate.
QUALITY_VOICED_RATIO_MIN = 0.30

# Utterances shorter than this are rejected without running the quality gate.
MIN_UTTERANCE_MS = 400

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent

STATIC_DIR = PACKAGE_DIR / "static"

OUT_DIR = REPO_ROOT / "data" / "acquisition" / "captured_utterances"
RAW_DIR = OUT_DIR / "raw"
PROCESSED_DIR = OUT_DIR / "processed"
REJECTED_DIR = OUT_DIR / "rejected"

OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REJECTED_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI()

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)


@app.get("/")
async def index():
    from fastapi.responses import FileResponse

    return FileResponse(STATIC_DIR / "index.html")


# ---------------------------------------------------------------------------
# Resampling helper (P1: native mic rate -> 16kHz pipeline rate)
# ---------------------------------------------------------------------------
def resample_to_target(chunk_f32: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample a float32 mono chunk from orig_sr to TARGET_SR."""
    if orig_sr == TARGET_SR:
        return chunk_f32
    g = math.gcd(int(orig_sr), TARGET_SR)
    up = TARGET_SR // g
    down = int(orig_sr) // g
    return resample_poly(chunk_f32, up, down).astype(np.float32)


# ---------------------------------------------------------------------------
# VAD segmenter (P1)
# ---------------------------------------------------------------------------
class VoiceSegmenter:
    def __init__(self, on_utterance_saved, on_frame_label):
        self.vad = webrtcvad.Vad(VAD_MODE)
        self.pcm_buffer = bytearray()
        self.ring_buffer = []  # (frame_bytes, is_speech), used for trigger/hangover decisions
        self.pre_roll = deque(
            maxlen=NUM_PRE_ROLL_FRAMES
        )  # raw frames, independent of VAD label
        self.triggered = False
        self.voiced_frames = []
        self.on_utterance_saved = on_utterance_saved
        self.on_frame_label = on_frame_label
        self.utterance_count = 0
        self.total_speech_ms = 0
        self.frame_index = 0

    def feed_resampled_int16_bytes(self, pcm_bytes: bytes):
        self.pcm_buffer.extend(pcm_bytes)
        while len(self.pcm_buffer) >= FRAME_BYTES:
            frame = bytes(self.pcm_buffer[:FRAME_BYTES])
            del self.pcm_buffer[:FRAME_BYTES]
            self._process_frame(frame)

    def _process_frame(self, frame: bytes):
        """
        ring_buffer holds recent VAD labels and decides when to trigger
        or release. pre_roll holds raw audio for every frame regardless
        of its VAD label, and is what actually gets flushed into the
        utterance on trigger.
        """
        is_speech = self.vad.is_speech(frame, TARGET_SR)
        self.frame_index += 1
        t_ms = self.frame_index * FRAME_MS
        self.on_frame_label(is_speech, t_ms)

        if not self.triggered:
            self.pre_roll.append(frame)

            self.ring_buffer.append((frame, is_speech))
            if len(self.ring_buffer) > NUM_TRIGGER_FRAMES:
                self.ring_buffer.pop(0)
            num_voiced = len([f for f, s in self.ring_buffer if s])
            if num_voiced > TRIGGER_RATIO * len(self.ring_buffer):
                self.triggered = True
                self.voiced_frames.extend(self.pre_roll)
                self.pre_roll.clear()
                self.ring_buffer = []
        else:
            self.voiced_frames.append(frame)
            self.ring_buffer.append((frame, is_speech))
            if len(self.ring_buffer) > NUM_PADDING_FRAMES:
                self.ring_buffer.pop(0)
            num_unvoiced = len([f for f, s in self.ring_buffer if not s])
            if num_unvoiced > TRIGGER_RATIO * len(self.ring_buffer):
                self._close_utterance()

    def _close_utterance(self):
        if self.voiced_frames:
            audio_bytes = b"".join(self.voiced_frames)
            raw_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            duration_ms = int(len(raw_int16) / TARGET_SR * 1000)

            timestamp = int(time.time())
            pending_index = self.utterance_count + 1
            base_name = f"utterance_{timestamp}_{pending_index}.wav"

            # Reject utterances that are too short to be a real word or phrase.
            if duration_ms < MIN_UTTERANCE_MS:
                sf.write(
                    str(REJECTED_DIR / base_name),
                    raw_int16,
                    TARGET_SR,
                    subtype="PCM_16",
                )
                self.voiced_frames = []
                self.ring_buffer = []
                self.triggered = False
                return

            # Re-run VAD at a stricter mode over the full utterance and
            # reject it if the voiced fraction is too low.
            quality_vad = webrtcvad.Vad(QUALITY_VAD_MODE)
            n_frames = len(raw_int16) // FRAME_SAMPLES
            if n_frames > 0:
                voiced_count = sum(
                    quality_vad.is_speech(
                        raw_int16[
                            i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES
                        ].tobytes(),
                        TARGET_SR,
                    )
                    for i in range(n_frames)
                )
                voiced_ratio = voiced_count / n_frames
            else:
                voiced_ratio = 0.0

            if voiced_ratio < QUALITY_VOICED_RATIO_MIN:
                sf.write(
                    str(REJECTED_DIR / base_name),
                    raw_int16,
                    TARGET_SR,
                    subtype="PCM_16",
                )
                self.voiced_frames = []
                self.ring_buffer = []
                self.triggered = False
                return

            self.utterance_count += 1
            self.total_speech_ms += duration_ms

            # Save the raw utterance for debugging.
            raw_path = RAW_DIR / base_name
            sf.write(str(raw_path), raw_int16, TARGET_SR, subtype="PCM_16")

            # Run P2 and save the processed utterance.
            t0 = time.perf_counter()
            processed_int16, report = run_pipeline(raw_int16, TARGET_SR)
            p2_latency_ms = (time.perf_counter() - t0) * 1000.0

            processed_path = PROCESSED_DIR / base_name
            sf.write(str(processed_path), processed_int16, TARGET_SR, subtype="PCM_16")

            self.on_utterance_saved(
                filename=base_name,
                duration_ms=duration_ms,
                p2_latency_ms=p2_latency_ms,
                measured_lufs=report.final_loudness_lufs,
                used_bs1770_gating=report.final_used_bs1770_gating,
                rnnoise_mean_speech_prob=report.rnnoise_mean_speech_prob,
            )
        self.voiced_frames = []
        self.ring_buffer = []
        self.triggered = False

    def flush(self):
        """Close any utterance still open at session end."""
        if self.triggered:
            self._close_utterance()


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------
@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()

    session_waveform = []  # full 16kHz float32 stream, for the end-of-session plot
    session_labels = []  # (t_ms, is_speech) per 30ms frame
    orig_sr_holder = {"sr": None}

    def on_frame_label(is_speech, t_ms):
        session_labels.append((t_ms, int(is_speech)))
        asyncio.create_task(
            websocket.send_text(
                json.dumps({"type": "vad", "label": int(is_speech), "t_ms": t_ms})
            )
        )

    def on_utterance_saved(
        filename,
        duration_ms,
        p2_latency_ms,
        measured_lufs,
        used_bs1770_gating,
        rnnoise_mean_speech_prob,
    ):
        asyncio.create_task(
            websocket.send_text(
                json.dumps(
                    {
                        "type": "utterance_saved",
                        "filename": filename,
                        "duration_ms": duration_ms,
                        "p2_latency_ms": round(p2_latency_ms, 1),
                        "measured_lufs": measured_lufs,
                        "used_bs1770_gating": used_bs1770_gating,
                        "rnnoise_mean_speech_prob": rnnoise_mean_speech_prob,
                    }
                )
            )
        )

    segmenter = VoiceSegmenter(on_utterance_saved, on_frame_label)
    level_state = {"last_sent": 0.0}

    try:
        while True:
            message = await websocket.receive()

            if "text" in message and message["text"] is not None:
                data = json.loads(message["text"])
                if data.get("type") == "config":
                    orig_sr_holder["sr"] = int(data["sampleRate"])
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "info",
                                "message": f"Server ready. Native SR={orig_sr_holder['sr']} -> resampling to {TARGET_SR} Hz "
                                f"(P1 gating + P2 preprocessing run per utterance)",
                            }
                        )
                    )
                elif data.get("type") == "stop":
                    segmenter.flush()
                    if session_waveform:
                        full = np.concatenate(session_waveform)
                        plot_name = save_session_plot(full, session_labels)
                        await websocket.send_text(
                            json.dumps({"type": "plot_saved", "filename": plot_name})
                        )
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "session_summary",
                                "utterances": segmenter.utterance_count,
                                "total_speech_ms": segmenter.total_speech_ms,
                            }
                        )
                    )

            elif "bytes" in message and message["bytes"] is not None:
                if orig_sr_holder["sr"] is None:
                    continue  # ignore audio until config received
                raw = message["bytes"]
                int16_arr = (
                    np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                )

                # Live level meter, throttled to ~10/sec.
                now = time.time()
                if now - level_state["last_sent"] > 0.1:
                    rms = (
                        float(np.sqrt(np.mean(int16_arr**2))) if len(int16_arr) else 0.0
                    )
                    level_state["last_sent"] = now
                    await websocket.send_text(json.dumps({"type": "level", "rms": rms}))

                resampled = resample_to_target(int16_arr, orig_sr_holder["sr"])
                session_waveform.append(resampled)
                pcm16 = (
                    np.clip(resampled * 32767, -32768, 32767).astype(np.int16).tobytes()
                )
                segmenter.feed_resampled_int16_bytes(pcm16)

    except WebSocketDisconnect:
        pass


def save_session_plot(waveform: np.ndarray, labels) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_axis = np.arange(len(waveform)) / TARGET_SR
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t_axis, waveform, linewidth=0.5, color="steelblue")

    for t_ms, is_speech in labels:
        if is_speech:
            start = (t_ms - FRAME_MS) / 1000
            end = t_ms / 1000
            ax.axvspan(start, end, color="orange", alpha=0.25, linewidth=0)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Audio Front-End (P1+P2) test - orange = frames VAD labeled as speech")
    fig.tight_layout()

    fname = OUT_DIR / f"session_plot_{int(time.time())}.png"
    fig.savefig(fname, dpi=130)
    plt.close(fig)
    return fname.name

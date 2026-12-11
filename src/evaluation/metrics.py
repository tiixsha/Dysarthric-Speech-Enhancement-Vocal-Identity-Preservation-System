"""Core speech enhancement and speaker identity evaluation metrics."""

from __future__ import annotations

import re

import librosa
import numpy as np

from common.audio import TARGET_SAMPLE_RATE, ensure_float32_audio

try:
    from pesq import pesq as _pesq_fn

    _PESQ_AVAILABLE = True
except ImportError:
    _pesq_fn = None
    _PESQ_AVAILABLE = False


def normalize_text(text: str) -> list[str]:
    """Lowercase, strip punctuation, and split into normalized words."""
    cleaned = re.sub(r"[^a-z0-9\s']", " ", str(text).lower())
    return [w for w in cleaned.split() if w]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute word-level Levenshtein WER between reference and hypothesis strings."""
    ref_words = normalize_text(reference)
    hyp_words = normalize_text(hypothesis)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    n, m = len(ref_words), len(hyp_words)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return float(dp[n, m] / n)


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D speaker embeddings."""
    a = np.asarray(emb_a, dtype=np.float32).ravel()
    b = np.asarray(emb_b, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_mcd_dtw(
    ref_audio: np.ndarray,
    deg_audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mfcc: int = 14,
) -> float:
    """Compute Mel-Cepstral Distortion (dB) with DTW alignment (excluding c0)."""
    ref = ensure_float32_audio(ref_audio)
    deg = ensure_float32_audio(deg_audio)
    mfcc_ref = librosa.feature.mfcc(
        y=ref, sr=sr, n_mfcc=n_mfcc, n_fft=1024, hop_length=256
    )[1:]
    mfcc_deg = librosa.feature.mfcc(
        y=deg, sr=sr, n_mfcc=n_mfcc, n_fft=1024, hop_length=256
    )[1:]

    _cost, wp = librosa.sequence.dtw(X=mfcc_ref, Y=mfcc_deg, metric="euclidean")
    path = wp[::-1]
    diffs = mfcc_ref[:, path[:, 0]] - mfcc_deg[:, path[:, 1]]
    frame_dist = np.sqrt(np.sum(diffs**2, axis=0))
    # Standard MCD scaling factor: (10 / ln(10)) * sqrt(2)
    mcd = (10.0 / np.log(10.0)) * np.sqrt(2.0) * float(np.mean(frame_dist))
    return float(mcd)


def compute_pesq(
    ref_audio: np.ndarray,
    deg_audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    mode: str = "wb",
) -> float | None:
    """Compute wideband PESQ if `pesq` is installed; align lengths to min(len)."""
    if not _PESQ_AVAILABLE or _pesq_fn is None:
        return None
    ref = ensure_float32_audio(ref_audio)
    deg = ensure_float32_audio(deg_audio)
    min_len = min(len(ref), len(deg))
    if min_len < int(0.25 * sr):
        return None
    try:
        return float(_pesq_fn(sr, ref[:min_len], deg[:min_len], mode))
    except Exception:
        return None


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float | None]:
    """Return p50 and p99 latencies in milliseconds."""
    if not latencies_ms:
        return {"p50_ms": None, "p99_ms": None}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


class WhisperASR:
    """Lazy-loaded Whisper ASR wrapper using HuggingFace transformers."""

    def __init__(
        self,
        model_id: str = "openai/whisper-base.en",
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import pipeline

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=0 if dev == "cuda" else -1,
        )

    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
        wav = ensure_float32_audio(audio)
        out = self.pipe({"array": wav, "sampling_rate": sr})
        return str(out.get("text", "")).strip()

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


_MCEP_ALPHA_16K = (
    0.42  # SPTK all-pass constant that approximates the Mel scale at 16 kHz
)
_MCEP_ORDER = 24
_FREQT_CACHE: dict[tuple[int, int, float], np.ndarray] = {}


def _freqt_matrix(n_in: int, order: int, alpha: float) -> np.ndarray:
    """Linear map of SPTK `freqt` (cepstrum -> warped cepstrum), cached.

    `freqt` is linear in its input, so applying the SPTK recursion to each unit
    vector once gives a matrix A with mc = A @ c for every frame.
    """
    key = (n_in, order, alpha)
    if key not in _FREQT_CACHE:
        eye = np.eye(n_in)
        g = np.zeros((order + 1, n_in))
        beta = 1.0 - alpha * alpha
        for i in range(n_in - 1, -1, -1):
            d = g.copy()
            g[0] = eye[i] + alpha * d[0]
            if order >= 1:
                g[1] = beta * d[0] + alpha * d[1]
            for j in range(2, order + 1):
                g[j] = d[j - 1] + alpha * (d[j] - g[j - 1])
        _FREQT_CACHE[key] = g
    return _FREQT_CACHE[key]


def world_mcep(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    order: int = _MCEP_ORDER,
    alpha: float = _MCEP_ALPHA_16K,
    frame_period_ms: float = 5.0,
) -> np.ndarray:
    """[order + 1, frames] mel-cepstrum of the WORLD spectral envelope.

    Same as `pysptk.sp2mc(pyworld.cheaptrick(...), order, alpha)`, the usual
    MCD front end (e.g. ESPnet), without needing to compile pysptk.
    """
    import pyworld

    x = ensure_float32_audio(audio).astype(np.float64)
    f0, t = pyworld.dio(x, sr, frame_period=frame_period_ms)
    f0 = pyworld.stonemask(x, f0, t, sr)
    sp = pyworld.cheaptrick(x, f0, t, sr)  # [frames, fft/2 + 1] power envelope
    c = np.fft.irfft(np.log(np.maximum(sp, 1e-16)), axis=1)[:, : sp.shape[1]]
    c[:, 0] /= 2.0
    return _freqt_matrix(c.shape[1], order, alpha) @ c.T


def compute_mcd_dtw(
    ref_audio: np.ndarray,
    deg_audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    order: int = _MCEP_ORDER,
) -> float:
    """Mel-Cepstral Distortion in dB, DTW-aligned, excluding c0 (energy).

    MCD = (10 / ln 10) * mean_t sqrt(2 * sum_{d=1..order} (c_d - c'_d)^2), with c
    the mel-cepstrum of the WORLD envelope (`world_mcep`). Typical values: about
    2-5 dB for vocoder copy synthesis, 5-10 dB for conversion/TTS.

    Earlier versions used `librosa.feature.mfcc`, whose cepstra are already in
    dB (10 * log10 power); applying the 10 / ln 10 factor on top inflated MCD
    about 10x (e.g. the 60 dB copy-synthesis figure).
    """
    mc_ref = world_mcep(ref_audio, sr, order)[1:]
    mc_deg = world_mcep(deg_audio, sr, order)[1:]

    _cost, wp = librosa.sequence.dtw(X=mc_ref, Y=mc_deg, metric="euclidean")
    path = wp[::-1]
    diffs = mc_ref[:, path[:, 0]] - mc_deg[:, path[:, 1]]
    frame_dist = np.sqrt(2.0 * np.sum(diffs**2, axis=0))
    return float((10.0 / np.log(10.0)) * np.mean(frame_dist))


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
        max_new_tokens: int | None = None,
    ) -> None:
        """`max_new_tokens` bounds the loops Whisper falls into on distorted audio."""
        import torch
        from transformers import pipeline

        self.generate_kwargs = (
            {"max_new_tokens": max_new_tokens} if max_new_tokens else {}
        )

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=0 if dev == "cuda" else -1,
            torch_dtype=torch.float16 if dev == "cuda" else torch.float32,
        )

    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
        wav = ensure_float32_audio(audio)
        out = self.pipe(
            {"array": wav, "sampling_rate": sr},
            generate_kwargs=self.generate_kwargs,
        )
        return str(out.get("text", "")).strip()

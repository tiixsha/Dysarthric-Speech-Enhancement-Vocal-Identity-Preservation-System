"""Unit tests for evaluation metrics (WER, cosine similarity, MCD-DTW, latencies)."""

import numpy as np

from evaluation.metrics import (
    compute_mcd_dtw,
    cosine_similarity,
    summarize_latencies,
    word_error_rate,
)


def test_word_error_rate():
    assert word_error_rate("Help me please!", "help me please") == 0.0
    assert word_error_rate("call my doctor", "call doctor") == 1.0 / 3.0
    assert word_error_rate("", "") == 0.0


def test_cosine_similarity():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert np.isclose(cosine_similarity(a, a), 1.0)
    assert np.isclose(cosine_similarity(a, b), 0.0)


def test_compute_mcd_dtw_identical_signal_is_zero():
    sr = 16000
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False, dtype=np.float32)
    audio = 0.25 * np.sin(2 * np.pi * 300.0 * t).astype(np.float32)
    mcd = compute_mcd_dtw(audio, audio, sr)
    assert mcd < 1e-4


def _speech_like(sr: int = 16000, seconds: float = 1.0) -> np.ndarray:
    """Gliding-F0 harmonic source over the full band plus a small noise floor."""
    rng = np.random.default_rng(0)
    t = np.arange(int(sr * seconds)) / sr
    phase = 2 * np.pi * np.cumsum(140 + 20 * np.sin(2 * np.pi * 3 * t)) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 55))
    x = 0.1 * x / np.abs(x).max() + 1e-3 * rng.standard_normal(len(t))
    return x.astype(np.float32)


def test_freqt_with_zero_alpha_is_truncation():
    from evaluation.metrics import _freqt_matrix

    assert np.allclose(_freqt_matrix(513, 24, 0.0), np.eye(25, 513))


def test_compute_mcd_dtw_is_in_a_realistic_db_range():
    """Gain only moves c0 (excluded); light noise gives a few dB, not tens."""
    audio = _speech_like()
    rng = np.random.default_rng(1)
    assert compute_mcd_dtw(audio, 0.5 * audio) < 0.5
    noisy = audio + 0.01 * rng.standard_normal(len(audio)).astype(np.float32)
    assert 1.0 < compute_mcd_dtw(audio, noisy) < 8.0


def test_summarize_latencies():
    stats = summarize_latencies([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["p50_ms"] == 30.0
    assert stats["p99_ms"] >= 49.0
    assert summarize_latencies([]) == {"p50_ms": None, "p99_ms": None}

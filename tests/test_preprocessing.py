"""Tests for the preprocessing chain."""

import numpy as np

from acquisition_preprocessing import preprocessing as P


class _PerfectDelayedDenoiser:
    """Returns its input unchanged but 20 ms late, like RNNoise's timing."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def process(self, x):
        d = P.RNNOISE_DELAY_SAMPLES
        n_frames = int(np.ceil(len(x) / P.RNNOISE_FRAME_SIZE))
        return np.concatenate([np.zeros(d, x.dtype), x[:-d]]), np.full(n_frames, 0.3)


def _speech_like(seconds=1.0):
    rng = np.random.default_rng(0)
    n = int(16000 * seconds)
    x = np.convolve(rng.standard_normal(n), np.ones(8) / 8, "same")
    return 0.2 * x * (0.3 + np.abs(np.sin(np.arange(n) / 2500)))


def test_rnnoise_blend_adds_no_echo(monkeypatch):
    monkeypatch.setattr(P, "RNNoiseDenoiser", _PerfectDelayedDenoiser)
    x = _speech_like()
    y, _ = P.reduce_noise_rnnoise(x)
    assert len(y) == len(x)
    inner = slice(200, -200)
    assert np.corrcoef(x[inner], y[inner])[0, 1] > 0.99


def test_real_rnnoise_delay_matches_the_constant():
    up = np.clip(_speech_like(2.0).repeat(3) * 32767, -32768, 32767).astype(np.int16)
    with P.RNNoiseDenoiser() as d:
        out, _ = d.process(up)
    a, b = up.astype(float), out.astype(float)
    lags = range(0, 1441, 480)
    score = [np.dot(a[: len(a) - k], b[k:]) for k in lags]
    assert list(lags)[int(np.argmax(score))] == P.RNNOISE_DELAY_SAMPLES


def test_rnnoise_is_off_by_default():
    pcm = (_speech_like() * 32767).astype(np.int16)
    out, report = P.run_pipeline(pcm)
    assert report.rnnoise_mean_speech_prob is None
    on, report_on = P.run_pipeline(pcm, use_rnnoise=True)
    assert 0.0 <= report_on.rnnoise_mean_speech_prob <= 1.0
    assert out.shape == on.shape == pcm.shape and not np.array_equal(out, on)

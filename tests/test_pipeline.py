"""Tests for Step 1 shared foundation (common.mel, common.audio, stubs) and pipeline."""

from pathlib import Path

import numpy as np
import soundfile as sf

from acquisition_preprocessing.feature_extraction import extract_features
from common.audio import TARGET_SAMPLE_RATE, ensure_float32_audio, float32_to_int16
from common.mel import MEL_CONFIG, compute_log_mel
from pipeline.orchestrator import SpeechEnhancementPipeline


def test_shared_mel_matches_hifigan_spec():
    sr = TARGET_SAMPLE_RATE
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    audio = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    mel = compute_log_mel(audio, sr)
    assert mel.shape[0] == MEL_CONFIG.n_mels == 80
    assert mel.dtype == np.float32
    assert float(mel.min()) >= np.log(MEL_CONFIG.min_clamp) - 1e-5

    # feature_extraction.extract_features must produce identical log_mel
    bundle = extract_features(audio, sr, device="cpu")
    np.testing.assert_allclose(bundle.log_mel, mel, atol=1e-5)
    assert bundle.mfcc.shape[0] == 120


def test_int16_roundtrip_helpers():
    t = np.linspace(0, 0.1, 1600, endpoint=False, dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    pcm16 = float32_to_int16(audio)
    assert pcm16.dtype == np.int16
    restored = ensure_float32_audio(pcm16)
    assert restored.dtype == np.float32
    np.testing.assert_allclose(restored, audio, atol=1e-3)


def test_stub_pipeline_wav_to_wav(tmp_path: Path):
    sr = TARGET_SAMPLE_RATE
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    audio = 0.2 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)

    in_wav = tmp_path / "input.wav"
    out_wav = tmp_path / "output.wav"
    sf.write(str(in_wav), audio, sr, subtype="PCM_16")

    pipeline = SpeechEnhancementPipeline(device="cpu")
    result = pipeline.run_wav(in_wav, out_wav)

    assert out_wav.is_file()
    out_audio, out_sr = sf.read(str(out_wav), dtype="float32")
    assert out_sr == TARGET_SAMPLE_RATE
    assert len(out_audio) > 0
    assert result.speaker_embedding.shape == (192,)
    assert np.isclose(np.linalg.norm(result.speaker_embedding), 1.0, atol=1e-4)
    assert result.intent.predicted_class == "none"
    assert result.intent.is_emergency is False
    for stage in (
        "preprocessing",
        "features",
        "embedding",
        "restore",
        "vocode",
        "classify",
        "total",
    ):
        assert stage in result.timings_ms
        assert result.timings_ms[stage] >= 0.0

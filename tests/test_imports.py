"""Smoke and pipeline tests for package imports, static assets, and audio processing."""

from pathlib import Path

import numpy as np


def test_acquisition_preprocessing_imports():
    from acquisition_preprocessing import (
        feature_extraction,
        preprocessing,
        rnnoise_backend,
        server,
    )

    assert preprocessing.PIPELINE_SAMPLE_RATE == 16000
    assert callable(feature_extraction.extract_features)
    assert callable(rnnoise_backend.RNNoiseDenoiser)
    assert server.STATIC_DIR.is_dir()
    assert (Path(server.STATIC_DIR) / "index.html").is_file()


def test_ecapa_package_import():
    import ecapa_tdnn

    assert ecapa_tdnn.__doc__ is not None


def test_preprocessing_to_feature_extraction_in_memory():
    from acquisition_preprocessing.feature_extraction import (
        extract_features,
        route_features,
    )
    from acquisition_preprocessing.preprocessing import (
        PIPELINE_SAMPLE_RATE,
        run_pipeline,
    )

    sr = PIPELINE_SAMPLE_RATE
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    audio = 0.2 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)

    processed_int16, report = run_pipeline(audio, sr)
    assert processed_int16.dtype == np.int16
    assert report.input_duration_s > 0.4

    bundle = extract_features(processed_int16, sr, device="cpu")
    routed = route_features(bundle)
    assert bundle.log_mel.shape[0] == 80
    assert bundle.mfcc.shape[0] == 120
    assert "speaker_identity_encoder_input" in routed
    assert "speech_restoration_model_input" in routed

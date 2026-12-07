"""Smoke tests for package imports and static assets."""

from pathlib import Path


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

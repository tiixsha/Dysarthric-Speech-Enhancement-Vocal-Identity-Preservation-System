"""Tests for VITS Digital Twin speaker reference selection and manifest filtering."""

from pathlib import Path

import pandas as pd

from vits_digital_twin.speaker_reference import (
    load_transcribed_dysarthric_manifest,
    select_speaker_references,
)


def test_load_transcribed_dysarthric_manifest(tmp_path: Path):
    csv_path = tmp_path / "split_manifest.csv"
    df = pd.DataFrame(
        [
            {
                "dataset": "torgo",
                "file_path": "processed_audio/a.wav",
                "global_speaker_id": "torgo_F01",
                "group": "dysarthric",
                "duration_sec": 3.5,
                "transcription": "hello world",
                "split": "train",
            },
            {
                "dataset": "torgo",
                "file_path": "processed_audio/b.wav",
                "global_speaker_id": "torgo_FC01",
                "group": "typical",
                "duration_sec": 3.0,
                "transcription": "hello world",
                "split": "train",
            },
            {
                "dataset": "uaspeech",
                "file_path": "processed_audio/c.wav",
                "global_speaker_id": "ua_F03",
                "group": "dysarthric",
                "duration_sec": 2.0,
                "transcription": None,
                "split": "train",
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    filtered = load_transcribed_dysarthric_manifest(csv_path, splits=("train", "val"))
    assert len(filtered) == 1
    assert filtered.iloc[0]["global_speaker_id"] == "torgo_F01"

    refs = select_speaker_references(filtered, tmp_path)
    assert "torgo_F01" in refs
    assert refs["torgo_F01"].name == "a.wav"

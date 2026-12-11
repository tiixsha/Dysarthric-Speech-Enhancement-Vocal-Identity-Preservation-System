"""Tests for control-to-dysarthric prompt matching in vc_targets."""

from pathlib import Path

import pandas as pd

from vits_digital_twin.vc_targets import build_control_dysarthric_pairs


def test_build_control_dysarthric_pairs_gender_matching(tmp_path: Path):
    csv_path = tmp_path / "split_manifest.csv"
    df = pd.DataFrame(
        [
            {
                "dataset": "torgo",
                "file_path": "processed_audio/dys_f.wav",
                "global_speaker_id": "torgo_F01",
                "group": "dysarthric",
                "gender": "female",
                "duration_sec": 4.0,
                "transcription": "Help me please",
                "split": "train",
            },
            {
                "dataset": "torgo",
                "file_path": "processed_audio/ctrl_m.wav",
                "global_speaker_id": "torgo_MC01",
                "group": "typical",
                "gender": "male",
                "duration_sec": 3.0,
                "transcription": "help me please",
                "split": "train",
            },
            {
                "dataset": "torgo",
                "file_path": "processed_audio/ctrl_f.wav",
                "global_speaker_id": "torgo_FC01",
                "group": "typical",
                "gender": "female",
                "duration_sec": 2.9,
                "transcription": "help me please",
                "split": "train",
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    pairs = build_control_dysarthric_pairs(csv_path, tmp_path)
    assert len(pairs) == 1
    assert pairs.iloc[0]["control_speaker_id"] == "torgo_FC01"
    assert pairs.iloc[0]["global_speaker_id"] == "torgo_F01"

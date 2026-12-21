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


def test_build_speaker_references_joins_train_clips(tmp_path: Path):
    import numpy as np
    import soundfile as sf

    from vits_digital_twin.vc_targets import build_speaker_references

    rows = []
    t = np.arange(16000 * 3) / 16000
    for k in range(6):
        wav = tmp_path / f"clip{k}.wav"
        sf.write(wav, (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), 16000)
        rows.append(
            {
                "global_speaker_id": "torgo_M09",
                "split": "train" if k < 5 else "val",
                "dysarthric_wav_path": str(wav),
                "duration_dysarthric": 3.0,
            }
        )
    refs, leftovers = build_speaker_references(
        pd.DataFrame(rows), tmp_path / "refs", seconds=7.0
    )
    info = sf.info(str(refs["torgo_M09"]))
    assert abs(info.duration - 7.0) < 0.05
    # 3 clips (~3 s each after trimming) were needed; the other 2 train clips are
    # left for the enrolment voiceprint, and the val clip is never used.
    assert len(leftovers["torgo_M09"]) == 2
    assert all("clip5" not in p for p in leftovers["torgo_M09"])

"""Unit tests for the restore command, with fake models."""

import numpy as np
import pytest

from asr_resynthesis.pipeline import ResynthesisResult
from asr_resynthesis.restore import joined_voice, restore_files, saved_voice
from common.audio import load_audio_16k, save_audio_16k


class _FakePipe:
    def __init__(self, accepted=True):
        self.accepted = accepted

    def run(self, audio, voice, sample_rate):
        return ResynthesisResult(
            transcript="help me",
            audio=np.full(1600, 0.5, dtype=np.float32) if self.accepted else audio,
            sample_rate=sample_rate,
            timings_ms={"asr": 1.0, "tts": 2.0, "total": 3.0},
            confidence=-0.1,
            accepted=self.accepted,
        )


def _wav(path, seconds=1.0, level=0.1):
    t = np.arange(int(seconds * 16000)) / 16000
    return save_audio_16k(path, level * np.sin(2 * np.pi * 220 * t))


def test_saves_original_and_restored(tmp_path):
    clip = _wav(tmp_path / "a.wav")
    out = tmp_path / "out"
    table = restore_files(_FakePipe(), [clip], tmp_path / "v.wav", out)
    assert table.loc[0, "accepted"]
    assert len(load_audio_16k(out / "a_original.wav")) == 16000
    assert len(load_audio_16k(out / "a_restored.wav")) == 1600
    assert (out / "restore_results.csv").is_file()


def test_unsure_clip_leaves_no_restored_file(tmp_path):
    clip = _wav(tmp_path / "a.wav")
    out = tmp_path / "out"
    restore_files(_FakePipe(), [clip], tmp_path / "v.wav", out)
    table = restore_files(_FakePipe(False), [clip], tmp_path / "v.wav", out)
    assert not table.loc[0, "accepted"]
    assert table.loc[0, "restored"] == ""
    assert not (out / "a_restored.wav").exists()


@pytest.mark.parametrize(
    "seconds, level, message", [(31, 0.1, "limit"), (1, 0.0, "silent")]
)
def test_unusable_recordings_are_errors(tmp_path, seconds, level, message):
    clip = _wav(tmp_path / "a.wav", seconds, level)
    with pytest.raises(ValueError, match=message):
        restore_files(_FakePipe(), [clip], tmp_path / "v.wav", tmp_path / "out")


def test_same_file_name_is_an_error(tmp_path):
    clips = [_wav(tmp_path / d / "a.wav") for d in ("x", "y")]
    with pytest.raises(ValueError, match="overwrite"):
        restore_files(_FakePipe(), clips, tmp_path / "v.wav", tmp_path / "out")


def test_voice_samples(tmp_path):
    _wav(tmp_path / "torgo_F03_ref30s.wav")
    assert saved_voice("F03", tmp_path) == saved_voice("torgo_F03", tmp_path)
    with pytest.raises(ValueError, match="torgo_F03"):
        saved_voice("F99", tmp_path)

    parts = [_wav(tmp_path / f"{i}.wav", 3) for i in range(2)]
    assert len(load_audio_16k(joined_voice(parts, tmp_path))) > 5 * 16000
    with pytest.raises(ValueError, match="at least"):
        joined_voice(parts[:1], tmp_path)

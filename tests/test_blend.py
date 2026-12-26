"""Unit tests for blending the untrained and trained Whisper weights."""

import numpy as np
import pandas as pd
import pytest
import torch

from asr_resynthesis import blend


def _model(value: float) -> torch.nn.Module:
    m = torch.nn.Linear(2, 2)
    for p in m.parameters():
        torch.nn.init.constant_(p, value)
    return m


@pytest.mark.parametrize("share, expected", [(0.0, 1.0), (0.25, 2.0), (1.0, 5.0)])
def test_set_blend_mixes_weights(share, expected):
    model = _model(9.0)
    blend.set_blend(
        model, blend.cpu_weights(_model(1.0)), blend.cpu_weights(_model(5.0)), share
    )
    for p in model.parameters():
        torch.testing.assert_close(p.detach(), torch.full_like(p, expected))


def test_set_blend_rejects_a_different_model():
    weights = blend.cpu_weights(_model(1.0))
    with pytest.raises(ValueError):
        blend.set_blend(_model(1.0), weights, {"weight": weights["weight"]}, 0.5)


def test_run_blends_always_mixes_from_the_untrained_weights(monkeypatch):
    monkeypatch.setattr(blend, "load_audio_16k", lambda p: np.zeros(4, np.float32))

    class _Recognizer:
        model = _model(0.0)

        def transcribe_scored(self, wav, sr):
            return str(self.model.bias[0].item()), -0.1

    clips = pd.DataFrame(
        {"eval_group": ["g"], "speaker": ["s"], "reference": ["r"], "path": ["a/b.wav"]}
    )
    rows = blend.run_blends(clips, _Recognizer(), blend.cpu_weights(_model(1.0)))
    assert rows["transcript"].tolist() == ["0.0", "0.25", "0.5", "0.75", "1.0"]
    assert rows["clip"].unique().tolist() == ["b.wav"]


def test_summary_splits_severity_and_flags_mismatches():
    rows = pd.DataFrame(
        {
            "trained_share": 0.0,
            "eval_group": "seen_spk_new_prompt",
            "speaker": ["torgo_M04", "torgo_M03"],
            "reference": "a b c d",
            "transcript": ["a b x y", "a b c d"],
        }
    )
    summary = blend.summarise(rows)
    wer = summary.set_index("group")["transcript_WER"].to_dict()
    assert wer == {"known_harder": 0.5, "known_clear": 0.0, "seen_spk_new_prompt": 0.25}
    assert len(blend.published_mismatches(summary)) == 1
    assert blend.published_mismatches(summary, shares=(1.0,)) == []
    summary.loc[summary["group"] == "seen_spk_new_prompt", "transcript_WER"] = 0.461
    assert blend.published_mismatches(summary) == []

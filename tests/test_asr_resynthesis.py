"""Unit tests for clean preprocessing defaults and RecognizeAndResynthesize."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from acquisition_preprocessing.preprocessing import PIPELINE_SAMPLE_RATE, run_pipeline
from asr_resynthesis.pipeline import RecognizeAndResynthesize, WhisperRecognizer
from asr_resynthesis.whisper_train import (
    _sentence_key,
    capped_wer,
    freeze_decoder_only,
    split_by_sentence,
)
from restoration.data import is_heldout_prompt


def test_run_pipeline_clean_defaults():
    sr = PIPELINE_SAMPLE_RATE
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    pcm16 = (0.2 * np.sin(2 * np.pi * 220.0 * t) * 32767.0).astype(np.int16)
    out, report = run_pipeline(pcm16, sr)
    assert out.dtype == np.int16
    assert report.rnnoise_mean_speech_prob is None


class _FakeASR:
    def __init__(self, text="help me please", confidence=-0.05, min_confidence=-0.4):
        self.result = (text, confidence)
        self.min_confidence = min_confidence

    def transcribe_scored(self, audio, sr=16000):
        return self.result


class _FakeTTS:
    def __init__(self):
        self.spoken = []

    def synthesize(self, text, reference_wav):
        self.spoken.append(text)
        return np.zeros(1600, dtype=np.float32)


def test_recognize_and_resynthesize_mocked(tmp_path):
    tts = _FakeTTS()
    pipe = RecognizeAndResynthesize(recognizer=_FakeASR(), resynthesizer=tts)
    res = pipe.run(np.zeros(800, dtype=np.float32), tmp_path / "ref.wav")
    assert res.accepted
    assert res.transcript == "help me please"
    assert tts.spoken == ["help me please"]
    assert res.audio.shape == (1600,)
    assert res.timings_ms["total"] >= 0.0


@pytest.mark.parametrize("text, confidence", [("bed is warm", -5.0), ("", -0.01)])
def test_untrusted_transcript_returns_the_original(tmp_path, text, confidence):
    tts = _FakeTTS()
    pipe = RecognizeAndResynthesize(
        recognizer=_FakeASR(text, confidence), resynthesizer=tts
    )
    recording = np.linspace(-0.5, 0.5, 800, dtype=np.float32)
    res = pipe.run(recording, tmp_path / "ref.wav")
    assert not res.accepted
    assert tts.spoken == []
    np.testing.assert_array_equal(res.audio, recording)
    assert res.confidence == confidence


def test_confidence_check_can_be_turned_off(tmp_path):
    tts = _FakeTTS()
    pipe = RecognizeAndResynthesize(
        recognizer=_FakeASR(confidence=-5.0, min_confidence=None),
        resynthesizer=tts,
        confidence_check=False,
    )
    assert pipe.run(np.zeros(800, dtype=np.float32), tmp_path / "ref.wav").accepted
    assert tts.spoken == ["help me please"]


@pytest.mark.parametrize("cutoff, accepted", [(-0.35, False), (-0.5, True)])
def test_cutoff_comes_from_the_recognizer(tmp_path, cutoff, accepted):
    pipe = RecognizeAndResynthesize(
        recognizer=_FakeASR(confidence=-0.4, min_confidence=cutoff),
        resynthesizer=_FakeTTS(),
    )
    res = pipe.run(np.zeros(800, dtype=np.float32), tmp_path / "ref.wav")
    assert res.accepted is accepted


def test_uncalibrated_model_is_an_error():
    with pytest.raises(ValueError, match="cutoff"):
        RecognizeAndResynthesize(
            recognizer=_FakeASR(min_confidence=None), resynthesizer=_FakeTTS()
        )


def test_transcribe_scored_ignores_prompt_tokens():
    class _Processor:
        @staticmethod
        def feature_extractor(wav, sampling_rate, return_tensors):
            return SimpleNamespace(input_features=torch.zeros(1, 80, 10))

        @staticmethod
        def batch_decode(ids, skip_special_tokens):
            return [" help "]

    class _Model:
        @staticmethod
        def generate(feats, **kwargs):
            # Two prompt tokens, then tokens 0 and 2.
            probs = torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.1, 0.8]])
            return {
                "sequences": torch.tensor([[1, 1, 0, 2]]),
                "scores": tuple(p.log()[None] for p in probs),
            }

    recognizer = WhisperRecognizer.__new__(WhisperRecognizer)
    recognizer.device = "cpu"
    recognizer.processor, recognizer.model = _Processor(), _Model()
    text, confidence = recognizer.transcribe_scored(np.zeros(1600, dtype=np.float32))
    assert text == "help"
    assert confidence == pytest.approx(np.log([0.5, 0.8]).mean())


def test_freeze_decoder_only():
    class _DummyWhisper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.encoder = torch.nn.Linear(8, 8)
            self.model.decoder = torch.nn.Linear(8, 8)

    dummy = _DummyWhisper()
    trainable, frozen = freeze_decoder_only(dummy)
    assert trainable > 0
    assert frozen > 0
    assert all(p.requires_grad for p in dummy.model.encoder.parameters())
    assert all(not p.requires_grad for p in dummy.model.decoder.parameters())


def test_split_by_sentence_has_no_leaks():
    texts = [f"this is spoken sentence number {i}" for i in range(200)]
    held = next(t for t in texts if is_heldout_prompt(t))
    # Same words, different punctuation, and not itself held out by the hash.
    variant = next(
        v
        for v in (held + "." * n for n in range(1, 200))
        if not is_heldout_prompt(v, 0.24)
    )
    rows = [
        {"global_speaker_id": spk, "split": split, "transcription": t}
        for spk, split in (
            ("torgo_F01", "train"),
            ("torgo_M04", "val"),
            ("torgo_F03", "test"),
        )
        for t in [*texts, variant, "slip", None]
    ]
    df = pd.DataFrame(rows).assign(dataset="torgo", group="dysarthric")
    train, val = split_by_sentence(df)

    train_keys = set(train["transcription"].map(_sentence_key))
    val_keys = set(val["transcription"].map(_sentence_key))
    assert train_keys and val_keys
    assert not train_keys & val_keys
    assert _sentence_key(held) not in train_keys | val_keys
    assert not any(is_heldout_prompt(t) for t in [*train_keys, *val_keys])
    for part in (train, val):
        assert set(part["global_speaker_id"]) == {"torgo_F01", "torgo_M04"}
    assert all(len(k.split()) >= 4 for k in val_keys)


def test_capped_wer_limits_each_clip_and_weights_by_words():
    # 1 word with 3 insertions counts as 1 error, not 3; 4 words with 1 error.
    assert capped_wer(["slip", "a b c d"], ["x y z w", "a b c e"]) == pytest.approx(
        2 / 5
    )

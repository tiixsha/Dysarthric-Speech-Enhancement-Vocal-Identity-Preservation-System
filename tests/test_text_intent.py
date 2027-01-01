"""Tests for the text intent classifier, with made-up word vectors (no downloads)."""

import zlib

import pytest
import torch

from common.interfaces import EMERGENCY_CLASSES
from intent_classifier.text_data import build_text_dataset, normalise
from intent_classifier.text_model import TextIntentClassifier
from intent_classifier.text_train import test as run_test_sentences
from intent_classifier.text_train import train

ORDINARY = ["what is the weather like", "play some music", "how do i bake bread"]


def _word_vectors(texts):
    """Every word gets its own fixed random vector."""

    def vector(word):
        generator = torch.Generator().manual_seed(zlib.crc32(word.encode()))
        return torch.randn(384, generator=generator)

    return [torch.stack([vector(w) for w in t.split() or [""]]) for t in texts]


@pytest.fixture(scope="module")
def data():
    clinc = {
        s: [f"{t} {s} {i}" for t in ORDINARY for i in range(20)]
        for s in ("train", "val", "test")
    }
    return build_text_dataset(clinc)


@pytest.fixture(scope="module")
def checkpoint(data, tmp_path_factory):
    path = tmp_path_factory.mktemp("intent") / "text.pt"
    return train(path, epochs=1, df=data, word_vectors=_word_vectors, device="cpu")


def test_dataset_covers_all_classes_without_overlap(data):
    assert data["text"].is_unique
    for split in ("train", "val", "test"):
        labels = set(data.loc[data["split"] == split, "label"])
        assert labels == {*EMERGENCY_CLASSES, "none"}
    # An alarm word on its own must never be taught as "none".
    ordinary = set(data.loc[data["label"] == "none", "text"])
    assert not ordinary & {"help", "ambulance", "fire", "pain", "mother"}


def test_normalise_ignores_case_and_punctuation():
    assert normalise("Help! I can\u2019t  breathe.") == "help i can't breathe"


def test_trained_model_tells_emergencies_from_ordinary_text(checkpoint, data):
    model = TextIntentClassifier(checkpoint, "cpu", _word_vectors)
    alert = model.classify("I need an ambulance!")
    assert alert.is_emergency
    assert alert.predicted_class == "Ambulance"
    assert alert.confidence >= model.threshold
    assert set(alert.probabilities) == set(EMERGENCY_CLASSES)

    calm = model.classify("Play some music")
    assert not calm.is_emergency
    assert calm.predicted_class == "none"

    result = run_test_sentences(checkpoint, data, _word_vectors)
    assert 0.0 <= result["false_alerts_ordinary"] <= 1.0


def test_empty_transcript_is_not_an_emergency(checkpoint):
    result = TextIntentClassifier(checkpoint, "cpu", _word_vectors).classify(" ... ")
    assert result.predicted_class == "none"
    assert not result.is_emergency


def test_missing_model_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="text_train"):
        TextIntentClassifier(tmp_path / "none.pt")

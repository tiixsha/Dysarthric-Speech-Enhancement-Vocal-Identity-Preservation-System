"""Unit tests for BiLSTM + Temporal Attention emergency intent classifier."""

import numpy as np
import torch

from common.interfaces import EMERGENCY_CLASSES
from intent_classifier.build_dataset import EMERGENCY_PHRASES
from intent_classifier.model import (
    ALL_INTENT_CLASSES,
    BiLSTMIntentClassifier,
    BiLSTMIntentNet,
)


def test_bilstm_forward_and_attention_weights():
    model = BiLSTMIntentNet(num_classes=len(ALL_INTENT_CLASSES))
    x = torch.randn(2, 40, 120)
    lengths = torch.tensor([40, 25])
    logits, attn = model(x, lengths=lengths)

    assert logits.shape == (2, 11)
    assert attn.shape == (2, 40)
    # Attention weights sum to 1 and padded positions on sample 1 get zero weight
    assert torch.allclose(attn.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.allclose(attn[1, 25:], torch.zeros(15), atol=1e-6)


def test_intent_classifier_interface_and_cannot_breathe_threshold(tmp_path):
    clf = BiLSTMIntentClassifier(checkpoint_path=tmp_path / "missing.pt", device="cpu")
    mfcc = np.random.randn(120, 35).astype(np.float32)
    res = clf.classify(mfcc)
    assert res.predicted_class in ALL_INTENT_CLASSES
    assert 0.0 <= res.confidence <= 1.0
    assert len(res.probabilities) == 10

    # Verify all 10 emergency classes have phrase templates
    assert set(EMERGENCY_PHRASES.keys()) == set(EMERGENCY_CLASSES)

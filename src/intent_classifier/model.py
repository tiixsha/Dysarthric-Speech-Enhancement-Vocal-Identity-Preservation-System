"""BiLSTM + Temporal Attention model and IntentClassifier wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common.config import PATHS
from common.interfaces import EMERGENCY_CLASSES, IntentResult

ALL_INTENT_CLASSES: tuple[str, ...] = (*EMERGENCY_CLASSES, "none")

DEFAULT_EMERGENCY_THRESHOLDS: dict[str, float] = dict.fromkeys(EMERGENCY_CLASSES, 0.85)
# Lower threshold for critical respiratory distress per Proposal Section 4.1.9.
DEFAULT_EMERGENCY_THRESHOLDS["Cannot Breathe"] = 0.70


class TemporalAttentionPooling(nn.Module):
    """Attention-weighted pooling over frame-level BiLSTM hidden states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self, h: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # h: [B, T, D]
        scores = self.proj(torch.tanh(h)).squeeze(-1)  # [B, T]
        if lengths is not None:
            max_t = h.size(1)
            mask = torch.arange(max_t, device=h.device).unsqueeze(
                0
            ) >= lengths.unsqueeze(1)
            scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)  # [B, T]
        pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # [B, D]
        return pooled, weights


class BiLSTMIntentNet(nn.Module):
    """2-layer BiLSTM (256/dir = 512 total) + Temporal Attention + linear head."""

    def __init__(
        self,
        input_dim: int = 120,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_classes: int = len(ALL_INTENT_CLASSES),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = TemporalAttentionPooling(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, 120]
        h, _ = self.bilstm(x)
        pooled, attn_weights = self.attention(h, lengths=lengths)
        logits = self.classifier(self.dropout(pooled))
        return logits, attn_weights


class BiLSTMIntentClassifier:
    """Inference wrapper implementing the common.interfaces.IntentClassifier protocol."""

    def __init__(
        self,
        checkpoint_path: str | Path = PATHS.intent_checkpoint_path,
        thresholds: dict[str, float] | None = None,
        overall_min_conf: float = 0.90,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = ALL_INTENT_CLASSES
        self.thresholds = thresholds or dict(DEFAULT_EMERGENCY_THRESHOLDS)
        self.overall_min_conf = overall_min_conf

        self.model = BiLSTMIntentNet(num_classes=len(self.classes)).to(self.device)
        ckpt_p = Path(checkpoint_path)
        if ckpt_p.exists():
            ckpt = torch.load(ckpt_p, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.no_grad()
    def classify(self, mfcc: np.ndarray) -> IntentResult:
        """Classify [120, T] MFCC matrix across the 10 emergency classes or 'none'."""
        arr = np.asarray(mfcc, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 120:
            raise ValueError(f"Expected MFCC shape [120, T], got {arr.shape}")

        # Transpose [120, T] -> [T, 120] and apply utterance-level CMVN
        feats = arr.T.copy()
        mean = feats.mean(axis=0, keepdims=True)
        std = feats.std(axis=0, keepdims=True) + 1e-6
        feats = (feats - mean) / std
        x = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        logits, _ = self.model(x)
        probs_t = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        prob_map = {cls: float(probs_t[i]) for i, cls in enumerate(self.classes)}
        best_idx = int(np.argmax(probs_t))
        pred_cls = self.classes[best_idx]
        conf = float(probs_t[best_idx])

        is_emergency = False
        if pred_cls != "none":
            cls_thresh = self.thresholds.get(pred_cls, 0.85)
            if conf >= cls_thresh and conf >= min(self.overall_min_conf, cls_thresh):
                is_emergency = True
        # Also trigger if 'Cannot Breathe' crosses its lower safety threshold
        cb_prob = prob_map.get("Cannot Breathe", 0.0)
        if cb_prob >= self.thresholds.get("Cannot Breathe", 0.70):
            pred_cls = "Cannot Breathe"
            conf = cb_prob
            is_emergency = True

        return IntentResult(
            predicted_class=pred_cls,
            confidence=conf,
            is_emergency=is_emergency,
            probabilities={k: prob_map[k] for k in EMERGENCY_CLASSES},
        )

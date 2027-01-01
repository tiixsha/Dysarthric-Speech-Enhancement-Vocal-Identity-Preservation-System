"""Emergency intent from Whisper's transcript: MiniLM word vectors -> BiLSTM + attention.

MiniLM is pretrained and stays frozen; it lets the classifier handle wordings that were
not in the training sentences. The BiLSTM reads the words in order, which is how it tells
"I am in pain" from "I am not in pain".
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from common.config import PATHS
from common.interfaces import EMERGENCY_CLASSES, IntentResult
from intent_classifier.model import ALL_INTENT_CLASSES, BiLSTMIntentNet
from intent_classifier.text_data import normalise

ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NONE_INDEX = ALL_INTENT_CLASSES.index("none")


def build_text_net() -> BiLSTMIntentNet:
    return BiLSTMIntentNet(input_dim=384, hidden_size=128, num_layers=1, dropout=0.3)


class WordVectors:
    """One 384-dim MiniLM vector per token of each sentence."""

    def __init__(self, device: str, name: str = ENCODER_NAME) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()

    @torch.no_grad()
    def __call__(self, texts: list[str], batch_size: int = 256) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**batch).last_hidden_state
            lengths = batch.attention_mask.sum(1).tolist()
            out += [h[:n] for h, n in zip(hidden, lengths, strict=True)]
        return out


def predict(net: BiLSTMIntentNet, vectors: list[torch.Tensor]) -> torch.Tensor:
    """Logits [N, 11]."""
    device = next(net.parameters()).device
    lengths = torch.tensor([len(v) for v in vectors], device=device)
    padded = pad_sequence(vectors, batch_first=True).to(device)
    return net(padded, lengths=lengths)[0]


class TextIntentClassifier:
    """Classifies a transcript. An alert is raised when the ten emergency classes together
    are more likely than the threshold, so doubt between, say, Pain and Doctor cannot
    cancel an alert. The threshold is chosen on validation sentences and saved with the
    model.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = PATHS.intent_text_checkpoint_path,
        device: str | None = None,
        word_vectors=None,
    ) -> None:
        path = Path(checkpoint_path)
        if not path.is_file():
            # Never fall back to an untrained model: it would miss emergencies silently.
            raise FileNotFoundError(
                f"No text intent model at '{path}'. "
                "Train it with: python -m intent_classifier.text_train"
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(path, map_location=self.device, weights_only=True)
        self.threshold = float(saved["threshold"])
        self.net = build_text_net().to(self.device)
        self.net.load_state_dict(saved["model_state"])
        self.net.eval()
        self.word_vectors = word_vectors or WordVectors(self.device)

    @torch.no_grad()
    def probabilities(self, texts: list[str]) -> torch.Tensor:
        """[N, 11] on the CPU, in the order of ALL_INTENT_CLASSES."""
        vectors = self.word_vectors([normalise(t) for t in texts])
        batches = [vectors[i : i + 256] for i in range(0, len(vectors), 256)]
        return torch.cat([predict(self.net, b).softmax(-1).cpu() for b in batches])

    def classify(self, text: str) -> IntentResult:
        if not normalise(text):
            return IntentResult(
                predicted_class="none",
                confidence=1.0,
                is_emergency=False,
                probabilities=dict.fromkeys(EMERGENCY_CLASSES, 0.0),
            )
        probs = self.probabilities([text])[0]
        by_class = {c: float(probs[i]) for i, c in enumerate(EMERGENCY_CLASSES)}
        emergency = 1.0 - float(probs[NONE_INDEX])
        alert = emergency >= self.threshold
        return IntentResult(
            predicted_class=max(by_class, key=by_class.get) if alert else "none",
            confidence=emergency if alert else 1.0 - emergency,
            is_emergency=alert,
            probabilities=by_class,
        )

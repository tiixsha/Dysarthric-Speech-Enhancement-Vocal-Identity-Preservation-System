"""Wrapper around fine-tuned ECAPA-TDNN for 192-dim speaker embedding extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common.audio import TARGET_SAMPLE_RATE, ensure_float32_audio, resample_16k


class ECAPASpeakerEncoder:
    """Extract L2-normalized 192-dim speaker embeddings via SpeechBrain ECAPA-TDNN."""

    def __init__(
        self,
        pretrained_dir: str
        | Path = "data/corpora/pretrained_models/spkrec-ecapa-voxceleb",
        checkpoint_path: str
        | Path
        | None = "data/corpora/checkpoints/ecapa_finetuned_best.pt",
        device: str | None = None,
    ) -> None:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(pretrained_dir),
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": self.device},
        )
        ckpt_p = Path(checkpoint_path) if checkpoint_path else None
        if ckpt_p and ckpt_p.exists():
            ckpt = torch.load(ckpt_p, map_location=self.device, weights_only=False)
            self.classifier.mods.embedding_model.load_state_dict(ckpt["encoder_state"])
        self.classifier.eval()

    @torch.no_grad()
    def encode(
        self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
    ) -> np.ndarray:
        wav = resample_16k(ensure_float32_audio(audio), sample_rate, TARGET_SAMPLE_RATE)
        tensor = torch.from_numpy(wav).unsqueeze(0).to(self.device)
        emb = self.classifier.encode_batch(tensor).squeeze().cpu().numpy()
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm
        return emb.astype(np.float32)

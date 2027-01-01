"""Centralized project path configuration (supports running from repo root)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved workspace directories and canonical artifact paths."""

    repo_root: Path
    data_dir: Path

    @classmethod
    def from_env(cls, repo_root: Path | None = None) -> ProjectPaths:
        root = Path(repo_root) if repo_root else DEFAULT_REPO_ROOT
        data_override = os.environ.get("DYSARTHRIA_DATA_DIR")
        data_dir = Path(data_override) if data_override else root / "data"
        return cls(repo_root=root, data_dir=data_dir)

    @property
    def acquisition_dir(self) -> Path:
        return self.data_dir / "acquisition" / "captured_utterances"

    @property
    def corpora_dir(self) -> Path:
        return self.data_dir / "corpora"

    @property
    def ecapa_dir(self) -> Path:
        return self.corpora_dir

    @property
    def ecapa_manifests_dir(self) -> Path:
        return self.ecapa_dir / "manifests"

    @property
    def ecapa_split_manifest(self) -> Path:
        return self.ecapa_manifests_dir / "split_manifest.csv"

    @property
    def ecapa_baseline_results(self) -> Path:
        return self.ecapa_manifests_dir / "baseline_similarity_results.csv"

    @property
    def ecapa_finetuned_test_results(self) -> Path:
        return self.ecapa_manifests_dir / "finetuned_test_similarity_results.csv"

    @property
    def ecapa_pretrained_dir(self) -> Path:
        return self.ecapa_dir / "pretrained_models" / "spkrec-ecapa-voxceleb"

    @property
    def ecapa_checkpoint_path(self) -> Path:
        return self.ecapa_dir / "checkpoints" / "ecapa_finetuned_best.pt"

    @property
    def vits_dir(self) -> Path:
        return self.data_dir / "vits_targets"

    @property
    def vits_manifest(self) -> Path:
        return self.vits_dir / "manifests" / "parallel_torgo_manifest.csv"

    @property
    def vocoder_dir(self) -> Path:
        return self.data_dir / "vocoder"

    @property
    def vocoder_pretrained_dir(self) -> Path:
        return self.vocoder_dir / "pretrained_models" / "tts-hifigan-libritts-16kHz"

    @property
    def vocoder_checkpoint_path(self) -> Path:
        return self.vocoder_dir / "checkpoints" / "hifigan_finetuned_best.pt"

    @property
    def intent_dir(self) -> Path:
        return self.data_dir / "intent"

    @property
    def intent_manifest(self) -> Path:
        return self.intent_dir / "manifests" / "intent_manifest.csv"

    @property
    def intent_checkpoint_path(self) -> Path:
        return self.intent_dir / "checkpoints" / "bilstm_intent_best.pt"

    @property
    def intent_clinc_path(self) -> Path:
        return self.intent_dir / "text" / "clinc150.json"

    @property
    def intent_text_checkpoint_path(self) -> Path:
        return self.intent_dir / "checkpoints" / "text_intent_best.pt"

    @property
    def restoration_dir(self) -> Path:
        return self.data_dir / "restoration"

    @property
    def restoration_cache_dir(self) -> Path:
        return self.restoration_dir / "cache"

    @property
    def restoration_checkpoint_path(self) -> Path:
        return self.restoration_dir / "checkpoints" / "restoration_best.pt"

    @property
    def backend_dir(self) -> Path:
        return self.data_dir / "backend"

    @property
    def backend_db_path(self) -> Path:
        return self.backend_dir / "dysarthria.db"

    @property
    def asr_resynthesis_dir(self) -> Path:
        return self.data_dir / "asr_resynthesis"

    @property
    def whisper_encoder_checkpoint_dir(self) -> Path:
        return self.asr_resynthesis_dir / "checkpoints" / "whisper_small_encoder_best"

    @property
    def whisper_blend_dir(self) -> Path:
        """The recogniser the system uses; made by `asr_resynthesis.blend --save`."""
        return self.asr_resynthesis_dir / "checkpoints" / "whisper_torgo_ua_blend"


PATHS = ProjectPaths.from_env()

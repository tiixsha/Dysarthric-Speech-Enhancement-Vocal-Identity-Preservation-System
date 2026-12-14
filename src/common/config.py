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
    def ecapa_dir(self) -> Path:
        return self.data_dir / "ecapa"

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
    def vocoder_wavs_dir(self) -> Path:
        return self.vocoder_dir / "wavs"

    @property
    def vocoder_embeddings_dir(self) -> Path:
        return self.vocoder_dir / "embeddings"

    @property
    def vocoder_filelists_dir(self) -> Path:
        return self.vocoder_dir / "filelists"

    @property
    def vocoder_pred_mels_dir(self) -> Path:
        return self.vocoder_dir / "pred_mels"

    @property
    def vocoder_checkpoints_dir(self) -> Path:
        return self.vocoder_dir / "checkpoints"

    @property
    def vocoder_generator_path(self) -> Path:
        return self.vocoder_checkpoints_dir / "generator_latest.pt"


PATHS = ProjectPaths.from_env()

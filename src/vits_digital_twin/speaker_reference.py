"""Select representative reference utterances per speaker for VITS Digital Twin conditioning."""

from pathlib import Path

import pandas as pd


def resolve_ecapa_audio_path(raw_path: str, data_root: Path) -> Path:
    """Resolve manifest audio path relative to data/ecapa when moved across directories."""
    p = Path(raw_path)
    if p.exists():
        return p
    norm = raw_path.replace("\\", "/")
    if "processed_audio/" in norm:
        rel = "processed_audio/" + norm.split("processed_audio/", 1)[1]
        candidate = data_root / rel
        if candidate.exists():
            return candidate
    return p


def load_transcribed_dysarthric_manifest(
    manifest_path: str | Path,
    splits: tuple[str, ...] = ("train", "val"),
) -> pd.DataFrame:
    """Load dysarthric rows with non-empty transcriptions for Digital Twin generation."""
    df = pd.read_csv(manifest_path)
    mask = (
        (df["group"] == "dysarthric")
        & (df["split"].isin(splits))
        & (df["transcription"].notna())
        & (df["transcription"].astype(str).str.strip() != "")
    )
    return df[mask].reset_index(drop=True)


def select_speaker_references(
    df: pd.DataFrame,
    data_root: Path,
    min_duration_sec: float = 2.0,
    max_duration_sec: float = 8.0,
) -> dict[str, Path]:
    """Pick the best reference utterance per speaker (preferring 2-8s duration)."""
    refs: dict[str, Path] = {}
    for spk, grp in df.groupby("global_speaker_id"):
        in_range = grp[
            (grp["duration_sec"] >= min_duration_sec)
            & (grp["duration_sec"] <= max_duration_sec)
        ]
        pool = in_range if len(in_range) > 0 else grp
        # Prefer utterance closest to 4.5s for clean timbre conditioning
        best_idx = (pool["duration_sec"] - 4.5).abs().idxmin()
        raw_path = str(pool.loc[best_idx, "file_path"])
        refs[str(spk)] = resolve_ecapa_audio_path(raw_path, data_root)
    return refs

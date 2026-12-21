"""Real parallel pairs from UA-Speech: dysarthric word -> healthy speaker, same word.

No voice conversion: the target is a real recording, and the pair is conditioned
on the *healthy* speaker's voiceprint (`target_speaker_id`, see
`restoration.data.prepare_cache`). That adds words TORGO lacks and shows the
network many voiceprint -> voice examples.

    python -m restoration.uaspeech          # write manifest and cache
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.config import PATHS
from restoration.data import HOLDOUT_FRACTION, prepare_cache
from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path


def build_uaspeech_pairs(
    manifest_path: str | Path, ecapa_root: Path, seed: int = 0
) -> pd.DataFrame:
    """One random same-gender healthy recording per dysarthric clip (no test speakers)."""
    df = pd.read_csv(manifest_path, low_memory=False)
    ua = df[(df["dataset"] != "torgo") & (df["split"] != "test")]
    ua = ua[ua["word_code"].notna()]
    # UW ("uncommon") words differ per block; the other lists repeat across blocks.
    uw = ua["word_code"].astype(str).str.startswith("UW")
    key = (
        ua["word_code"]
        .astype(str)
        .where(~uw, ua["block"].astype(str) + "_" + ua["word_code"].astype(str))
    )
    ua = ua.assign(word=key)
    healthy = ua[ua["group"] == "typical"]
    controls = dict(list(healthy.groupby(["word", "gender"])))
    rows = []
    for n, (_, r) in enumerate(ua[ua["group"] == "dysarthric"].iterrows()):
        pool = controls.get((r["word"], r["gender"]))
        if pool is None:
            continue
        c = pool.sample(1, random_state=seed + n).iloc[0]
        target = str(resolve_ecapa_audio_path(str(c["file_path"]), ecapa_root))
        rows.append(
            {
                "global_speaker_id": r["global_speaker_id"],
                "split": r["split"],
                "transcription": r["word"],
                "dysarthric_wav_path": str(
                    resolve_ecapa_audio_path(str(r["file_path"]), ecapa_root)
                ),
                "target_speaker_id": c["global_speaker_id"],
                "clean_target_wav_path": target,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Build the UA-Speech restoration cache")
    p.add_argument(
        "--cache-dir", type=Path, default=PATHS.restoration_dir / "cache_uaspeech"
    )
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    pairs = build_uaspeech_pairs(PATHS.ecapa_split_manifest, PATHS.ecapa_dir)
    if a.limit:
        pairs = pairs.sample(a.limit, random_state=0).reset_index(drop=True)
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = a.cache_dir / "manifest.csv"
    pairs.to_csv(manifest, index=False)
    out = prepare_cache(manifest, a.cache_dir, holdout_fraction=HOLDOUT_FRACTION)
    idx = pd.read_csv(out)
    print(idx.groupby("split")[["src_frames", "tgt_frames"]].median(), len(idx))


if __name__ == "__main__":
    main()

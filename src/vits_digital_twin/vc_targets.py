"""Generate voice-converted clean targets from TORGO control speakers (FreeVC).

Pairs each dysarthric TORGO utterance with a gender-matched control utterance
reading the exact same prompt, converts the control speech to the dysarthric
speaker's vocal identity, and scores SECS with fine-tuned ECAPA-TDNN.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

from common.config import PATHS
from vits_digital_twin.generate_targets import (
    compute_embedding,
    load_ecapa_scorer,
    resample_to_16k,
)
from vits_digital_twin.speaker_reference import (
    resolve_ecapa_audio_path,
    select_speaker_references,
)

DEFAULT_VC_MODEL = "voice_conversion_models/multilingual/vctk/freevc24"


def build_control_dysarthric_pairs(
    manifest_path: str | Path,
    ecapa_root: Path,
    splits: tuple[str, ...] = ("train", "val"),
) -> pd.DataFrame:
    """Match each transcribed dysarthric utterance with a control utterance of the same prompt."""
    df = pd.read_csv(manifest_path)
    torgo = df[(df["dataset"] == "torgo") & df["transcription"].notna()].copy()
    torgo["norm_text"] = torgo["transcription"].astype(str).str.strip().str.lower()
    torgo = torgo[torgo["norm_text"] != ""].reset_index(drop=True)

    dys = torgo[(torgo["group"] == "dysarthric") & (torgo["split"].isin(splits))].copy()
    ctrl = torgo[torgo["group"] == "typical"].copy()

    # Index control utterances by normalized prompt text (prefer 1.5-6.0s clean clips)
    ctrl_by_text: dict[str, list[dict]] = {}
    for _, row in ctrl.iterrows():
        ctrl_by_text.setdefault(row["norm_text"], []).append(row.to_dict())

    speaker_refs = select_speaker_references(dys, ecapa_root)
    rows = []
    for _, d_row in dys.iterrows():
        candidates = ctrl_by_text.get(d_row["norm_text"])
        if not candidates:
            continue
        same_gender = [c for c in candidates if c.get("gender") == d_row.get("gender")]
        pool = same_gender if same_gender else candidates
        # Pick control clip closest to 3.0s for natural fluent pacing
        best_ctrl = min(pool, key=lambda c: abs(float(c["duration_sec"]) - 3.0))

        spk = str(d_row["global_speaker_id"])
        rows.append(
            {
                "global_speaker_id": spk,
                "split": d_row["split"],
                "gender": d_row.get("gender", ""),
                "transcription": d_row["transcription"],
                "dysarthric_wav_path": str(
                    resolve_ecapa_audio_path(str(d_row["file_path"]), ecapa_root)
                ),
                "control_speaker_id": best_ctrl["global_speaker_id"],
                "control_wav_path": str(
                    resolve_ecapa_audio_path(str(best_ctrl["file_path"]), ecapa_root)
                ),
                "reference_wav_path": str(speaker_refs[spk]),
                "duration_dysarthric": float(d_row["duration_sec"]),
                "duration_control": float(best_ctrl["duration_sec"]),
            }
        )
    return pd.DataFrame(rows)


def generate_vc_targets(
    manifest_path: Path = PATHS.ecapa_split_manifest,
    ecapa_root: Path = PATHS.ecapa_dir,
    output_dir: Path = PATHS.vits_dir,
    checkpoint_path: Path = PATHS.ecapa_checkpoint_path,
    vc_model: str = DEFAULT_VC_MODEL,
    min_secs: float | None = None,
    limit: int | None = None,
) -> Path:
    from TTS.api import TTS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs_df = build_control_dysarthric_pairs(manifest_path, ecapa_root)
    if limit is not None:
        pairs_df = pairs_df.head(limit).copy()

    wav_root = output_dir / "vc_wav"
    manifest_dir = output_dir / "manifests"
    wav_root.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    tts = TTS(model_name=vc_model).to(device)
    scorer = load_ecapa_scorer(
        PATHS.ecapa_pretrained_dir,
        checkpoint_path,
        device,
    )
    cos = torch.nn.CosineSimilarity(dim=0)

    records = []
    for _idx, row in tqdm(
        pairs_df.iterrows(), total=len(pairs_df), desc="Generating VC targets"
    ):
        spk = str(row["global_speaker_id"])
        dys_path = Path(row["dysarthric_wav_path"])
        ctrl_path = Path(row["control_wav_path"])
        ref_path = Path(row["reference_wav_path"])

        spk_dir = wav_root / spk
        spk_dir.mkdir(parents=True, exist_ok=True)
        raw_vc = spk_dir / f"{dys_path.stem}_vc_raw.wav"
        out_vc = spk_dir / f"{dys_path.stem}_vc.wav"

        if not out_vc.exists():
            tts.voice_conversion_to_file(
                source_wav=str(ctrl_path),
                target_wav=str(ref_path),
                file_path=str(raw_vc),
            )
            vc_dur = resample_to_16k(raw_vc, out_vc)
            raw_vc.unlink(missing_ok=True)
        else:
            vc_dur = float(sf.info(str(out_vc)).duration)

        e_dys = compute_embedding(scorer, dys_path, device)
        e_vc = compute_embedding(scorer, out_vc, device)
        secs = float(cos(e_dys, e_vc).item())

        rec = row.to_dict()
        rec["clean_target_wav_path"] = str(out_vc)
        rec["duration_clean"] = vc_dur
        rec["secs_score"] = secs
        records.append(rec)

    res_df = pd.DataFrame(records)
    if min_secs is not None and len(res_df) > 0:
        res_df = res_df[res_df["secs_score"] >= min_secs].reset_index(drop=True)

    out_manifest = manifest_dir / "parallel_torgo_vc_manifest.csv"
    res_df.to_csv(out_manifest, index=False)
    return out_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate FreeVC voice-converted targets from TORGO control speech"
    )
    parser.add_argument("--manifest", type=Path, default=PATHS.ecapa_split_manifest)
    parser.add_argument("--ecapa-root", type=Path, default=PATHS.ecapa_dir)
    parser.add_argument("--output-dir", type=Path, default=PATHS.vits_dir)
    parser.add_argument("--checkpoint", type=Path, default=PATHS.ecapa_checkpoint_path)
    parser.add_argument("--min-secs", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out = generate_vc_targets(
        manifest_path=args.manifest,
        ecapa_root=args.ecapa_root,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        min_secs=args.min_secs,
        limit=args.limit,
    )
    df = pd.read_csv(out)
    print(f"Saved {len(df)} VC pairs to {out}")
    if len(df) > 0:
        print(
            f"Mean SECS: {df['secs_score'].mean():.4f}, "
            f"Mean dys dur: {df['duration_dysarthric'].mean():.2f}s, "
            f"Mean VC dur: {df['duration_clean'].mean():.2f}s"
        )


if __name__ == "__main__":
    main()

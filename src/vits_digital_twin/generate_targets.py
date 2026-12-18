"""Generate clean Digital Twin target waveforms via speaker-conditioned VITS (YourTTS).

Produces pseudo-parallel (dysarthric_input, clean_digital_twin_target) pairs for
transcribed TORGO utterances and scores each pair with fine-tuned ECAPA-TDNN SECS.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

from vits_digital_twin.speaker_reference import (
    load_transcribed_dysarthric_manifest,
    resolve_ecapa_audio_path,
    select_speaker_references,
)

DEFAULT_MODEL = "tts_models/multilingual/multi-dataset/your_tts"
TARGET_SR = 16000


def load_ecapa_scorer(
    pretrained_dir: Path,
    checkpoint_path: Path | None,
    device: str,
):
    """Load fine-tuned ECAPA-TDNN for Speaker Embedding Cosine Similarity (SECS)."""
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(pretrained_dir),
        local_strategy=LocalStrategy.COPY,
        run_opts={"device": device},
    )
    if checkpoint_path and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        classifier.mods.embedding_model.load_state_dict(ckpt["encoder_state"])
    classifier.eval()
    return classifier


@torch.no_grad()
def compute_embedding(classifier, wav_path: Path, device: str) -> torch.Tensor:
    signal, fs = torchaudio.load(str(wav_path))
    if signal.shape[0] > 1:
        signal = signal[:1]
    if fs != TARGET_SR:
        signal = torchaudio.functional.resample(signal, fs, TARGET_SR)
    return classifier.encode_batch(signal.to(device)).squeeze().cpu()


def resample_to_16k(in_path: Path, out_path: Path) -> float:
    signal, fs = torchaudio.load(str(in_path))
    if signal.shape[0] > 1:
        signal = signal.mean(dim=0, keepdim=True)
    if fs != TARGET_SR:
        signal = torchaudio.functional.resample(signal, fs, TARGET_SR)
    audio_np = signal.squeeze(0).numpy()
    sf.write(str(out_path), audio_np, TARGET_SR, subtype="PCM_16")
    return float(len(audio_np) / TARGET_SR)


def generate_targets(
    manifest_path: Path,
    ecapa_data_root: Path,
    output_dir: Path,
    checkpoint_path: Path | None = None,
    model_name: str = DEFAULT_MODEL,
    limit: int | None = None,
    skip_secs: bool = False,
) -> Path:
    try:
        from TTS.api import TTS
    except ImportError as exc:
        raise ImportError(
            "coqui-tts is required for VITS/YourTTS generation. "
            "Install it in .venv before running generate_targets.py."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_transcribed_dysarthric_manifest(manifest_path, splits=("train", "val"))
    if limit is not None:
        df = df.head(limit).copy()

    speaker_refs = select_speaker_references(df, ecapa_data_root)
    wav_out_root = output_dir / "wav"
    manifest_out_dir = output_dir / "manifests"
    wav_out_root.mkdir(parents=True, exist_ok=True)
    manifest_out_dir.mkdir(parents=True, exist_ok=True)

    tts = TTS(model_name=model_name).to(device)
    scorer = None
    if not skip_secs:
        scorer = load_ecapa_scorer(
            ecapa_data_root / "pretrained_models" / "spkrec-ecapa-voxceleb",
            checkpoint_path,
            device,
        )
    cos = torch.nn.CosineSimilarity(dim=0)

    records = []
    for _idx, row in tqdm(df.iterrows(), total=len(df), desc="Generating VITS targets"):
        spk = str(row["global_speaker_id"])
        dys_path = resolve_ecapa_audio_path(str(row["file_path"]), ecapa_data_root)
        ref_path = speaker_refs[spk]
        spk_dir = wav_out_root / spk
        spk_dir.mkdir(parents=True, exist_ok=True)

        stem = dys_path.stem
        raw_tts_path = spk_dir / f"{stem}_raw.wav"
        target_path = spk_dir / f"{stem}_clean.wav"

        if not target_path.exists():
            tts.tts_to_file(
                text=str(row["transcription"]).strip(),
                speaker_wav=str(ref_path),
                language="en",
                file_path=str(raw_tts_path),
            )
            clean_dur = resample_to_16k(raw_tts_path, target_path)
            raw_tts_path.unlink(missing_ok=True)
        else:
            info = sf.info(str(target_path))
            clean_dur = float(info.duration)

        secs_score = None
        if scorer is not None and dys_path.exists():
            e_dys = compute_embedding(scorer, dys_path, device)
            e_clean = compute_embedding(scorer, target_path, device)
            secs_score = float(cos(e_dys, e_clean).item())

        records.append(
            {
                "global_speaker_id": spk,
                "split": row["split"],
                "transcription": row["transcription"],
                "dysarthric_wav_path": str(dys_path),
                "clean_target_wav_path": str(target_path),
                "reference_wav_path": str(ref_path),
                "duration_dysarthric": float(row["duration_sec"]),
                "duration_clean": clean_dur,
                "secs_score": secs_score,
            }
        )

    out_manifest = manifest_out_dir / "parallel_torgo_manifest.csv"
    pd.DataFrame(records).to_csv(out_manifest, index=False)
    return out_manifest


def main():
    parser = argparse.ArgumentParser(description="Generate VITS Digital Twin targets")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/corpora/manifests/split_manifest.csv"),
    )
    parser.add_argument("--ecapa-root", type=Path, default=Path("data/corpora"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/vits_targets"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/corpora/checkpoints/ecapa_finetuned_best.pt"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-secs", action="store_true")
    args = parser.parse_args()

    out = generate_targets(
        manifest_path=args.manifest,
        ecapa_data_root=args.ecapa_root,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        limit=args.limit,
        skip_secs=args.skip_secs,
    )
    print(f"Saved pseudo-parallel manifest to {out}")


if __name__ == "__main__":
    main()

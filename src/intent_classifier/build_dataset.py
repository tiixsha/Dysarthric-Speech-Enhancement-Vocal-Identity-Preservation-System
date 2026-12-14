"""Build speaker-disjoint emergency phrase dataset (10 emergency classes + 'none')."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

from common.audio import load_audio_16k, save_audio_16k
from common.config import PATHS
from vits_digital_twin.generate_targets import DEFAULT_MODEL as YOURTTS_MODEL
from vits_digital_twin.generate_targets import resample_to_16k
from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path

EMERGENCY_PHRASES: dict[str, list[str]] = {
    "Help": [
        "Help",
        "Help me",
        "Please help me",
        "I need help right now",
        "Somebody help",
    ],
    "Emergency": [
        "Emergency",
        "This is an emergency",
        "We have an emergency",
        "Please send help emergency",
    ],
    "Pain": [
        "Pain",
        "I am in pain",
        "Severe chest pain",
        "It hurts so much",
        "I have bad pain",
    ],
    "Fall": [
        "Fall",
        "I fell down",
        "I had a fall",
        "Help I cannot get up after falling",
    ],
    "Doctor": [
        "Doctor",
        "Call the doctor",
        "I need a doctor",
        "Please get my doctor now",
    ],
    "Ambulance": [
        "Ambulance",
        "Call an ambulance",
        "Send an ambulance now",
        "We need an ambulance",
    ],
    "Hospital": [
        "Hospital",
        "Take me to the hospital",
        "I need to go to the hospital",
    ],
    "Danger": [
        "Danger",
        "I am in danger",
        "There is danger here",
        "Watch out danger",
    ],
    "Cannot Breathe": [
        "Cannot breathe",
        "I cannot breathe",
        "I am having trouble breathing",
        "Help I cannot catch my breath",
    ],
    "Call Family": [
        "Call family",
        "Please call my family",
        "Call my daughter or son",
        "Contact my caregiver now",
    ],
}


def add_noise_snr(
    audio: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Add Gaussian background noise at a target SNR (dB)."""
    sig_power = float(np.mean(audio**2)) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    out = audio + noise
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    return (out / peak).astype(np.float32) if peak > 1.0 else out.astype(np.float32)


def build_intent_dataset(
    ecapa_manifest: Path = PATHS.ecapa_split_manifest,
    ecapa_root: Path = PATHS.ecapa_dir,
    output_dir: Path = PATHS.intent_dir,
    none_per_split: dict[str, int] | None = None,
    variants_per_phrase: int = 2,
    seed: int = 42,
) -> Path:
    from TTS.api import TTS

    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(ecapa_manifest)
    none_counts = none_per_split or {"train": 600, "val": 120, "test": 150}

    wav_root = output_dir / "wav"
    manifest_dir = output_dir / "manifests"
    wav_root.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # Pick 1 clean reference clip per speaker, preserving speaker-disjoint test split
    spk_refs: dict[str, dict[str, list[Path]]] = {"train": {}, "val": {}, "test": {}}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        for spk, grp in sub.groupby("global_speaker_id"):
            in_range = grp[(grp["duration_sec"] >= 2.0) & (grp["duration_sec"] <= 7.0)]
            pool = in_range if len(in_range) > 0 else grp
            best_idx = (pool["duration_sec"] - 4.0).abs().idxmin()
            spk_refs[split_name][str(spk)] = [
                resolve_ecapa_audio_path(
                    str(pool.loc[best_idx, "file_path"]), ecapa_root
                )
            ]

    tts = TTS(model_name=YOURTTS_MODEL).to(device)
    records = []

    # 1. Synthesize 10 emergency classes across speakers per split
    for split_name in ("train", "val", "test"):
        speakers = sorted(spk_refs[split_name].keys())
        for label, phrases in tqdm(
            EMERGENCY_PHRASES.items(), desc=f"Synthesizing {split_name} emergency"
        ):
            safe_label = label.lower().replace(" ", "_")
            cls_dir = wav_root / split_name / safe_label
            cls_dir.mkdir(parents=True, exist_ok=True)

            for p_idx, phrase in enumerate(phrases):
                for v_idx in range(variants_per_phrase):
                    spk = py_rng.choice(speakers)
                    ref_wav = spk_refs[split_name][spk][0]
                    raw_out = cls_dir / f"{safe_label}_p{p_idx}_v{v_idx}_{spk}_raw.wav"
                    clean_out = cls_dir / f"{safe_label}_p{p_idx}_v{v_idx}_{spk}.wav"
                    if not clean_out.exists():
                        tts.tts_to_file(
                            text=phrase,
                            speaker_wav=str(ref_wav),
                            language="en",
                            file_path=str(raw_out),
                        )
                        dur = resample_to_16k(raw_out, clean_out)
                        raw_out.unlink(missing_ok=True)
                        # Add mild realistic noise augmentation on train variants
                        if split_name == "train" and v_idx % 2 == 1:
                            wav_arr = load_audio_16k(clean_out)
                            noisy = add_noise_snr(
                                wav_arr, float(rng.uniform(12.0, 24.0)), rng
                            )
                            save_audio_16k(clean_out, noisy)
                    else:
                        dur = float(sf.info(str(clean_out)).duration)

                    records.append(
                        {
                            "file_path": str(clean_out),
                            "speaker_id": spk,
                            "label": label,
                            "split": split_name,
                            "duration_sec": dur,
                            "source": "yourtts_aug",
                        }
                    )

    # 2. Sample 'none' distractors from existing corpus (speaker-disjoint test)
    for split_name, count in none_counts.items():
        sub = df[(df["split"] == split_name) & (df["duration_sec"] >= 0.8)]
        sampled = sub.sample(n=min(count, len(sub)), random_state=seed)
        for _, row in sampled.iterrows():
            wav_p = resolve_ecapa_audio_path(str(row["file_path"]), ecapa_root)
            records.append(
                {
                    "file_path": str(wav_p),
                    "speaker_id": str(row["global_speaker_id"]),
                    "label": "none",
                    "split": split_name,
                    "duration_sec": float(row["duration_sec"]),
                    "source": str(row["dataset"]),
                }
            )

    out_csv = manifest_dir / "intent_manifest.csv"
    pd.DataFrame(records).to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Build emergency intent dataset")
    parser.add_argument("--variants", type=int, default=2)
    args = parser.parse_args()
    out = build_intent_dataset(variants_per_phrase=args.variants)
    df = pd.read_csv(out)
    print(f"Saved {len(df)} intent samples to {out}")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()

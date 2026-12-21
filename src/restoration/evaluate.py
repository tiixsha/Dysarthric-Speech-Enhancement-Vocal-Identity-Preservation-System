"""Evaluate a restoration checkpoint: does it beat raw dysarthric audio?

Test groups (prompts per `restoration.data.is_heldout_prompt`):
    seen_spk_new_prompt   the 7 training speakers, prompts never trained on
    F03_new_prompt        unseen speaker, prompts never trained on  (the real test)
    F03_seen_prompt       unseen speaker, prompts trained on with other speakers

Systems: `raw` audio; `passthrough` (preprocess + HiFi-GAN, no restoration, shows
what the rest of the chain costs); one per checkpoint; `target` (the FreeVC training
target, an upper bound; only for the 7 training speakers).

WER is corpus-level (total errors / total words, Whisper). Whisper sometimes loops
on distorted audio and inserts dozens of words, so `WER_capped` limits each clip to
100%; compare systems on that one. SECS is against an
enrolled voiceprint built from clips that are not evaluated; the conditioning
voiceprint uses yet other clips.

    python -m restoration.evaluate --checkpoints mel=<a.pt> hubert=<b.pt> --out-dir <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common.audio import load_audio_16k, save_audio_16k, trim_silence
from common.config import PATHS
from common.mel import compute_log_mel
from evaluation.metrics import (
    WhisperASR,
    cosine_similarity,
    normalize_text,
    word_error_rate,
)
from restoration.data import _preprocess, _trim_target, is_heldout_prompt
from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path

ENROL_CLIPS = 10


def build_eval_list(
    per_group: int, seed: int = 0, min_words: int = 1
) -> tuple[pd.DataFrame, dict, dict]:
    """(clips to evaluate, conditioning clips per speaker, scoring clips per speaker)."""
    df = pd.read_csv(PATHS.ecapa_split_manifest, low_memory=False)
    df = df[(df["dataset"] == "torgo") & (df["group"] == "dysarthric")]
    df = df[df["transcription"].notna()].copy()
    df["path"] = [
        str(resolve_ecapa_audio_path(str(p), PATHS.ecapa_dir)) for p in df["file_path"]
    ]
    new = df["transcription"].map(is_heldout_prompt)
    f03 = df["global_speaker_id"] == "torgo_F03"
    df["eval_group"] = np.select(
        [~f03 & new, f03 & new, f03 & ~new],
        ["seen_spk_new_prompt", "F03_new_prompt", "F03_seen_prompt"],
        "",
    )
    long_enough = df["transcription"].map(lambda t: len(normalize_text(t)) >= min_words)
    groups = [
        g.sample(min(per_group, len(g)), random_state=seed)
        for name, g in df[long_enough].groupby("eval_group")
        if name
    ]
    ev = pd.concat(groups).reset_index(drop=True)
    cond, score = {}, {}
    rest = df[~df["path"].isin(ev["path"]) & (df["duration_sec"] >= 2.0)]
    for spk, g in rest.groupby("global_speaker_id"):
        paths = g.sample(frac=1.0, random_state=seed)["path"].tolist()
        cond[spk], score[spk] = (
            paths[:ENROL_CLIPS],
            paths[ENROL_CLIPS : 2 * ENROL_CLIPS],
        )
    return ev, cond, score


def voiceprint(encoder, paths: list[str]) -> np.ndarray:
    v = np.mean([encoder.encode(trim_silence(load_audio_16k(p))) for p in paths], 0)
    return (v / np.linalg.norm(v)).astype(np.float32)


def summarize(res: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    res = res.assign(capped=np.minimum(res["errors"], res["words"]))
    g = res.groupby(by)
    out = pd.DataFrame(
        {
            "n": g.size(),
            "WER": g["errors"].sum() / g["words"].sum(),
            "WER_capped": g["capped"].sum() / g["words"].sum(),
            "SECS": g["secs"].mean(),
            "seconds": g["seconds"].mean(),
        }
    )
    return out.round(3)


def evaluate_checkpoints(
    checkpoints: dict[str, Path],
    per_group: int = 150,
    whisper_model: str = "openai/whisper-base.en",
    audio_dir: Path | None = None,
    save_per_group: int = 8,
    vc_manifest: Path | None = None,
    min_words: int = 1,
) -> pd.DataFrame:
    from common.speaker import ECAPASpeakerEncoder
    from restoration.inference import ConformerRestorer
    from vocoder.hifigan import HiFiGANVocoder

    ev, cond_paths, score_paths = build_eval_list(per_group, min_words=min_words)
    encoder = ECAPASpeakerEncoder(
        pretrained_dir=PATHS.ecapa_pretrained_dir,
        checkpoint_path=PATHS.ecapa_checkpoint_path,
    )
    restorers = {n: ConformerRestorer(c) for n, c in checkpoints.items()}
    vocoder = HiFiGANVocoder(pretrained_dir=PATHS.vocoder_pretrained_dir)
    asr = WhisperASR(model_id=whisper_model, max_new_tokens=48)
    cond = {s: voiceprint(encoder, p) for s, p in cond_paths.items()}
    score = {s: voiceprint(encoder, p) for s, p in score_paths.items()}
    targets = {}
    if vc_manifest is not None and vc_manifest.exists():
        m = pd.read_csv(vc_manifest)
        targets = {
            Path(d).name: (t, c)
            for d, t, c in zip(
                m["dysarthric_wav_path"],
                m["clean_target_wav_path"],
                m["control_wav_path"],
                strict=True,
            )
        }

    rows = []
    for k, r in ev.iterrows():
        if k % 25 == 0:
            print(f"clip {k}/{len(ev)}", flush=True)
        spk = r["global_speaker_id"]
        raw = trim_silence(load_audio_16k(r["path"]))
        mel = compute_log_mel(_preprocess(raw))
        outs = {
            "raw": raw,
            "passthrough": vocoder.vocode(mel),
        }
        for name, restorer in restorers.items():
            kw = {"audio": raw} if restorer.needs_audio else {}
            outs[name] = vocoder.vocode(restorer.restore(mel, cond[spk], **kw))
        tgt = targets.get(Path(r["path"]).name)
        if tgt is not None:
            outs["target"] = _trim_target(
                load_audio_16k(tgt[0]), load_audio_16k(tgt[1])
            )
        words = len(normalize_text(r["transcription"]))
        for name, audio in outs.items():
            hyp = asr.transcribe(audio)
            rows.append(
                {
                    "eval_group": r["eval_group"],
                    "speaker": spk,
                    "length": "sentence" if words >= 3 else "word",
                    "system": name,
                    "reference": r["transcription"],
                    "hypothesis": hyp,
                    "errors": word_error_rate(r["transcription"], hyp) * words,
                    "words": words,
                    "secs": cosine_similarity(encoder.encode(audio), score[spk]),
                    "seconds": len(audio) / 16000,
                }
            )
            nth = int((ev["eval_group"][:k] == r["eval_group"]).sum())
            if audio_dir is not None and nth < save_per_group:
                stem = f"{r['eval_group']}_{nth:02d}_{spk}"
                save_audio_16k(audio_dir / f"{stem}_{name}.wav", audio)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate the restoration model")
    p.add_argument(
        "--checkpoints",
        nargs="+",
        default=[f"restored={PATHS.restoration_checkpoint_path}"],
        help="name=path, one per model to compare",
    )
    p.add_argument("--per-group", type=int, default=150)
    p.add_argument("--min-words", type=int, default=1, help="4 = sentences only")
    p.add_argument("--whisper-model", default="openai/whisper-base.en")
    p.add_argument("--out-dir", type=Path, default=PATHS.restoration_dir / "eval")
    p.add_argument(
        "--vc-manifest",
        type=Path,
        default=PATHS.vits_dir / "manifests" / "parallel_torgo_vc_ref30s_manifest.csv",
    )
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    res = evaluate_checkpoints(
        {n: Path(c) for n, c in (x.split("=", 1) for x in a.checkpoints)},
        a.per_group,
        a.whisper_model,
        a.out_dir / "audio",
        vc_manifest=a.vc_manifest,
        min_words=a.min_words,
    )
    res.to_csv(a.out_dir / "results.csv", index=False)
    for by in (
        ["eval_group", "system"],
        ["eval_group", "length", "system"],
        ["speaker", "system"],
    ):
        print(summarize(res, by).to_string(), "\n")


if __name__ == "__main__":
    main()

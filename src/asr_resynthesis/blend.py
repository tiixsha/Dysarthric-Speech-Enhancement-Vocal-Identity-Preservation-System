"""Blend the untrained and encoder-trained Whisper, and test each mix (no training).

Encoder training helped the speakers it was trained on but hurt the unseen speaker F03.
Averaging the two sets of weights, `(1 - share) * untrained + share * trained`, can keep
part of the gain with less of the damage.

Transcripts only: YourTTS is not run, so this takes minutes. Each mix is tested on the
135 test clips of `asr_resynthesis.evaluate`, on the validation clips of `whisper_train`
(known speakers, sentences never trained on), and on single words from two UA-Speech
speakers that are never trained on (`UA_unseen_speakers`).

Share 0.5 is the mix to judge, fixed before any results were seen. F03 is the only unseen
speaker, so picking whichever share scores best on it would be tuning on the test set;
the other shares only show the trend. Shares 0 and 1 repeat the published results, and
the script warns if they do not match (only share 0 is checked for another checkpoint).

    python -m asr_resynthesis.blend
    python -m asr_resynthesis.blend --trained <other checkpoint> --out-dir <new folder>

`--save` writes the 50/50 mix as a normal Whisper folder instead of testing. The cutoff
must have been calibrated for that same mix, because it is stored with the model:

    python -m asr_resynthesis.blend --trained <checkpoint> --save --min-confidence -0.35
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from asr_resynthesis import uaspeech
from asr_resynthesis.evaluate import UNTRAINED_MODEL, check_model
from asr_resynthesis.whisper_train import capped_wer, split_by_sentence
from common.audio import TARGET_SAMPLE_RATE, load_audio_16k
from common.config import PATHS

SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
HARD_SPEAKERS = {f"torgo_{s}" for s in ("F01", "M01", "M02", "M04", "M05")}
# Transcript WER in docs/RESTORATION_COMPARISON.md, section 2.1.
PUBLISHED = {
    0.0: {
        "F03_new_prompt": 0.194,
        "F03_seen_prompt": 0.189,
        "seen_spk_new_prompt": 0.461,
    },
    1.0: {
        "F03_new_prompt": 0.265,
        "F03_seen_prompt": 0.156,
        "seen_spk_new_prompt": 0.373,
    },
}


@torch.no_grad()
def set_blend(
    model: torch.nn.Module,
    untrained: dict[str, torch.Tensor],
    trained: dict[str, torch.Tensor],
    share: float,
) -> None:
    """Overwrite `model`'s weights with the mix. `share` is the trained part, 0 to 1."""
    params = dict(model.named_parameters())
    if not params.keys() == untrained.keys() == trained.keys():
        raise ValueError("The two models do not have the same parameters.")
    for name, p in params.items():
        p.copy_(torch.lerp(untrained[name], trained[name], share))


def cpu_weights(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}


def save_blend(
    model,
    processor,
    trained: dict[str, torch.Tensor],
    out_dir: Path,
    min_confidence: float,
    share: float = 0.5,
) -> None:
    """Mix `trained` into the untrained `model` and save it with its cutoff."""
    from asr_resynthesis.pipeline import CUTOFF_FILE

    set_blend(model, cpu_weights(model), trained, share)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    note = {"min_confidence": min_confidence, "trained_share": share}
    (out_dir / CUTOFF_FILE).write_text(json.dumps(note), encoding="utf-8")


def load_clips() -> pd.DataFrame:
    """Test and validation clips: eval_group, speaker, reference, path."""
    from restoration.evaluate import build_eval_list
    from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path

    test, _, _ = build_eval_list(45, min_words=4)
    manifest = pd.read_csv(PATHS.ecapa_split_manifest, low_memory=False)
    _, val = split_by_sentence(manifest)
    val["eval_group"] = "validation"
    ua = uaspeech.unseen_speaker_clips(manifest)
    ua["eval_group"] = "UA_unseen_speakers"
    for df in (val, ua):
        df["path"] = [
            str(resolve_ecapa_audio_path(str(p), PATHS.ecapa_dir))
            for p in df["file_path"]
        ]
    clips = pd.concat([test, val, ua], ignore_index=True).rename(
        columns={"global_speaker_id": "speaker", "transcription": "reference"}
    )
    return clips[["eval_group", "speaker", "reference", "path"]]


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Transcript WER per mix and group; known test speakers also split by severity."""
    known = rows[rows["eval_group"] == "seen_spk_new_prompt"]
    hard = known["speaker"].isin(HARD_SPEAKERS)
    parts = pd.concat(
        [
            rows,
            known[hard].assign(eval_group="known_harder"),
            known[~hard].assign(eval_group="known_clear"),
        ]
    )
    out = [
        {
            "trained_share": share,
            "group": group,
            "n": len(g),
            "transcript_WER": capped_wer(
                g["reference"].tolist(), g["transcript"].tolist()
            ),
        }
        for (share, group), g in parts.groupby(["trained_share", "eval_group"])
    ]
    return pd.DataFrame(out).round(3)


def published_mismatches(
    summary: pd.DataFrame, shares=tuple(PUBLISHED), tolerance: float = 0.01
) -> list[str]:
    """Differences from the published WER at `shares` (empty if they agree)."""
    wer = summary.set_index(["trained_share", "group"])["transcript_WER"].to_dict()
    return [
        f"share {share:g}, {group}: got {wer[share, group]:.3f}, "
        f"published {expected:.3f}"
        for share in shares
        for group, expected in PUBLISHED[share].items()
        if (share, group) in wer and abs(wer[share, group] - expected) > tolerance
    ]


def run_blends(
    clips: pd.DataFrame, recognizer, trained: dict[str, torch.Tensor], shares=SHARES
) -> pd.DataFrame:
    """One row per clip and mix. `recognizer` must hold the untrained model."""
    untrained = cpu_weights(recognizer.model)
    audio = [load_audio_16k(p) for p in clips["path"]]
    rows = []
    for share in shares:
        set_blend(recognizer.model, untrained, trained, share)
        for i, (clip, wav) in enumerate(zip(clips.itertuples(), audio, strict=True)):
            if i % 50 == 0:
                print(f"trained share {share:g}: clip {i}/{len(clips)}", flush=True)
            text, confidence = recognizer.transcribe_scored(wav, TARGET_SAMPLE_RATE)
            rows.append(
                {
                    "trained_share": share,
                    "eval_group": clip.eval_group,
                    "speaker": clip.speaker,
                    "reference": str(clip.reference).strip(),
                    "transcript": text,
                    "confidence": confidence,
                    "clip": Path(clip.path).name,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Test mixes of untrained/trained Whisper")
    p.add_argument("--trained", type=Path, default=PATHS.whisper_encoder_checkpoint_dir)
    p.add_argument("--out-dir", type=Path, default=PATHS.asr_resynthesis_dir / "eval")
    p.add_argument(
        "--limit", type=int, help="only this many random clips, for a quick check"
    )
    p.add_argument(
        "--save",
        nargs="?",
        type=Path,
        const=PATHS.whisper_blend_dir,
        help="save the 50/50 mix to this folder and stop, without testing",
    )
    p.add_argument("--min-confidence", type=float, help="cutoff to store with --save")
    a = p.parse_args()
    if a.save and a.min_confidence is None:
        p.error("--save needs --min-confidence, calibrated for this mix")
    check_model(str(a.trained))

    from transformers import WhisperForConditionalGeneration

    from asr_resynthesis.pipeline import WhisperRecognizer

    trained = cpu_weights(WhisperForConditionalGeneration.from_pretrained(a.trained))
    if a.save:
        untrained = WhisperRecognizer(UNTRAINED_MODEL, device="cpu")
        save_blend(
            untrained.model, untrained.processor, trained, a.save, a.min_confidence
        )
        print(f"Saved the 50/50 mix of '{a.trained}' to {a.save}")
        return

    clips = load_clips()
    if a.limit:
        clips = clips.sample(min(a.limit, len(clips)), random_state=0)
    rows = run_blends(clips, WhisperRecognizer(UNTRAINED_MODEL), trained)
    summary = summarise(rows)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if a.limit else ""
    rows_path = a.out_dir / f"blend_results{suffix}.csv"
    summary_path = a.out_dir / f"blend_summary{suffix}.csv"
    rows.to_csv(rows_path, index=False)
    summary.to_csv(summary_path, index=False)
    table = summary.pivot(
        index="group", columns="trained_share", values="transcript_WER"
    )
    print(f"\nTranscript WER by share of the trained model:\n{table.to_string()}")
    print(f"\nSaved {rows_path} and {summary_path}")
    if a.limit:
        return
    published_model = (
        a.trained.resolve() == PATHS.whisper_encoder_checkpoint_dir.resolve()
    )
    shares = (0.0, 1.0) if published_model else (0.0,)
    label = " and ".join(f"{s:g}" for s in shares)
    problems = published_mismatches(summary, shares)
    if problems:
        print(f"\nWARNING: share {label} does not match the published results:")
        print("\n".join(f"  {x}" for x in problems))
    else:
        print(f"Share {label} matches the published results.")


if __name__ == "__main__":
    main()

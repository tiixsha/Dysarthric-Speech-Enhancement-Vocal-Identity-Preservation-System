"""Encoder-only fine-tuning of Whisper-small.en on dysarthric speech.

TORGO by default. `--uaspeech-per-speaker N` adds up to N single-word clips from each of
13 UA-Speech speakers (see `asr_resynthesis.uaspeech`). Keep N moderate: UA-Speech has no
sentences, and using all of it would outnumber TORGO's. Validation is always TORGO
sentences, so runs with and without UA-Speech can be compared.

Freezing the decoder prevents the model from memorizing TORGO's ~100 training
sentences while adapting the acoustic encoder to dysarthric articulation.
Runs in full fp32 precision for GTX/RTX stability.

Splits are by sentence, not by clip (see `split_by_sentence`): the manifest's own
train/val split repeats the same sentences on both sides, and its train part contains
the sentences `restoration.evaluate` tests on.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from asr_resynthesis import uaspeech
from common.audio import TARGET_SAMPLE_RATE, load_audio_16k
from common.config import PATHS
from evaluation.metrics import normalize_text, word_error_rate
from restoration.data import HOLDOUT_FRACTION, is_heldout_prompt
from vits_digital_twin.speaker_reference import resolve_ecapa_audio_path

TEST_SPEAKER = "torgo_F03"
VAL_FRACTION = 0.12


def _sentence_key(text: object) -> str:
    """Words only, so punctuation or case variants count as the same sentence."""
    return " ".join(normalize_text(str(text)))


def split_by_sentence(
    df: pd.DataFrame, val_fraction: float = VAL_FRACTION, val_min_words: int = 4
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a manifest into (train, val) with no sentence shared between them.

    Neither part contains the test speaker or any sentence held out for testing
    (`is_heldout_prompt`). Val sentences are a further slice of the same hash and are
    also removed from train. Val keeps only sentences of `val_min_words` or more:
    single words score badly even on clean speech.
    """
    df = df[
        (df["dataset"] == "torgo")
        & (df["group"] == "dysarthric")
        & df["transcription"].notna()
    ].copy()
    key = df["transcription"].map(_sentence_key)
    df, key = df[key != ""], key[key != ""]
    text = df["transcription"]
    test_keys = set(key[text.map(is_heldout_prompt)])
    upper = HOLDOUT_FRACTION + val_fraction
    val_keys = set(key[text.map(lambda t: is_heldout_prompt(t, upper))]) - test_keys

    known = (df["global_speaker_id"] != TEST_SPEAKER) & df["split"].isin(
        ["train", "val"]
    )
    long_enough = key.str.split().str.len() >= val_min_words
    train = df[known & ~key.isin(test_keys | val_keys)]
    val = df[known & key.isin(val_keys) & long_enough]
    return train.reset_index(drop=True), val.reset_index(drop=True)


class WhisperClipDataset(Dataset):
    """Loads dysarthric audio + transcript pairs for Whisper fine-tuning."""

    def __init__(self, df: pd.DataFrame, ecapa_root: Path, processor) -> None:
        self.df = df.reset_index(drop=True)
        self.ecapa_root = ecapa_root
        self.processor = processor

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.df.iloc[idx]
        wav = load_audio_16k(
            resolve_ecapa_audio_path(str(row["file_path"]), self.ecapa_root)
        )
        feats = self.processor.feature_extractor(
            wav, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt"
        ).input_features[0]
        labels = self.processor.tokenizer(str(row["transcription"]).strip()).input_ids
        return {
            "input_features": feats,
            "labels": torch.tensor(labels, dtype=torch.long),
            "text": str(row["transcription"]).strip(),
        }


def collate_whisper_batch(batch, pad_token_id: int):
    input_features = torch.stack([b["input_features"] for b in batch])
    max_len = max(len(b["labels"]) for b in batch)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        lbl = b["labels"]
        labels[i, : len(lbl)] = lbl
    return {
        "input_features": input_features,
        "labels": labels,
        "texts": [b["text"] for b in batch],
    }


def freeze_decoder_only(model) -> tuple[int, int]:
    """Freeze Whisper decoder + embeddings; keep only the audio encoder trainable."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.model.encoder.parameters():
        p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable, frozen


def capped_wer(refs: list[str], hyps: list[str]) -> float:
    """Total errors / total words, each clip capped at 100%, as `restoration.evaluate`."""
    errors = words = 0.0
    for ref, hyp in zip(refs, hyps, strict=True):
        n = len(normalize_text(ref))
        errors += min(n, word_error_rate(ref, hyp) * n)
        words += n
    return errors / words if words else 1.0


@torch.no_grad()
def evaluate_whisper_wer(
    model, processor, loader: DataLoader, device: str
) -> tuple[float, dict[str, float]]:
    """Capped WER over the whole loader: (overall, per speaker). Needs shuffle=False."""
    model.eval()
    refs: list[str] = []
    hyps: list[str] = []
    for batch in loader:
        feats = batch["input_features"].to(device)
        gen_ids = model.generate(feats, max_new_tokens=48)
        hyps += processor.batch_decode(gen_ids, skip_special_tokens=True)
        refs += batch["texts"]
    speakers = loader.dataset.df["global_speaker_id"].tolist()
    by_speaker = {}
    for spk in sorted(set(speakers)):
        idx = [i for i, s in enumerate(speakers) if s == spk]
        by_speaker[spk] = capped_wer([refs[i] for i in idx], [hyps[i] for i in idx])
    return capped_wer(refs, hyps), by_speaker


def _format_by_speaker(by_speaker: dict[str, float]) -> str:
    return " ".join(
        f"{s.removeprefix('torgo_')}={w:.2f}" for s, w in by_speaker.items()
    )


def train_whisper_encoder(
    model_id: str = "openai/whisper-small.en",
    manifest_path: Path = PATHS.ecapa_split_manifest,
    ecapa_root: Path = PATHS.ecapa_dir,
    output_dir: Path = PATHS.whisper_encoder_checkpoint_dir,
    epochs: int = 5,
    batch_size: int = 4,
    lr: float = 1e-5,
    seed: int = 0,
    uaspeech_per_speaker: int = 0,
) -> Path | None:
    """Returns the best checkpoint's folder, or None if no epoch beat the start."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    manifest = pd.read_csv(manifest_path, low_memory=False)
    train_df, val_df = split_by_sentence(manifest)
    print(
        f"train={len(train_df)} clips, val={len(val_df)} clips of "
        f"{val_df['transcription'].map(_sentence_key).nunique()} unseen sentences, "
        f"{val_df['global_speaker_id'].nunique()} speakers"
    )
    if uaspeech_per_speaker:
        ua_df = uaspeech.training_clips(manifest, uaspeech_per_speaker, seed)
        missing = [
            p
            for p in ua_df["file_path"]
            if not resolve_ecapa_audio_path(str(p), ecapa_root).exists()
        ]
        if missing:
            raise SystemExit(
                f"{len(missing)} of {len(ua_df)} UA-Speech clips were not found under "
                f"{ecapa_root}, for example {missing[0]}"
            )
        train_df = pd.concat([train_df, ua_df], ignore_index=True)
        print(
            f"added {len(ua_df)} UA-Speech clips from "
            f"{ua_df['global_speaker_id'].nunique()} speakers: train={len(train_df)}"
        )

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id).to(device)
    trainable, frozen = freeze_decoder_only(model)
    # Batch 4 peaks at 6.3 GB without this and 2.9 GB with it (whisper-small.en).
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    print(
        f"Whisper encoder-only: trainable={trainable:,}, frozen={frozen:,} on {device}"
    )

    train_ds = WhisperClipDataset(train_df, ecapa_root, processor)
    val_ds = WhisperClipDataset(val_df, ecapa_root, processor)

    pad_id = processor.tokenizer.pad_token_id or 50256
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_whisper_batch(b, pad_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_whisper_batch(b, pad_id),
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )

    best_wer, by_spk = evaluate_whisper_wer(model, processor, val_loader, device)
    print(f"Pre-train val WER: {best_wer:.4f}  {_format_by_speaker(by_spk)}")
    saved = False

    for epoch in range(epochs):
        model.train()
        # Keep frozen decoder in eval mode
        model.model.decoder.eval()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            feats = batch["input_features"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_features=feats, labels=labels)
            loss = out.loss
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            if not (torch.isfinite(loss) and torch.isfinite(grad_norm)):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) or gradient "
                    f"({grad_norm.item()}); check GPU memory or lower --batch-size"
                )
            optimizer.step()
            total_loss += loss.item()

        val_wer, by_spk = evaluate_whisper_wer(model, processor, val_loader, device)
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch + 1}/{epochs}  loss={avg_loss:.4f}  val_WER={val_wer:.4f}")
        print(f"  {_format_by_speaker(by_spk)}")
        if val_wer < best_wer:
            best_wer = val_wer
            saved = True
            output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)
            print(f"  -> saved best checkpoint to {output_dir}")

    if not saved:
        print("No epoch beat the pre-trained model; nothing was saved.")
    return output_dir if saved else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the Whisper encoder")
    parser.add_argument("--model-id", default="openai/whisper-small.en")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--uaspeech-per-speaker",
        type=int,
        default=0,
        help="UA-Speech clips to add per speaker (0 = TORGO only)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PATHS.whisper_encoder_checkpoint_dir
    )
    args = parser.parse_args()
    if args.uaspeech_per_speaker and (
        args.output_dir.resolve() == PATHS.whisper_encoder_checkpoint_dir.resolve()
    ):
        parser.error(
            "give --output-dir a new folder, or the TORGO-only model is overwritten"
        )
    train_whisper_encoder(
        model_id=args.model_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        uaspeech_per_speaker=args.uaspeech_per_speaker,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

"""Text labels for UA-Speech clips, and which of them may be used for training.

UA-Speech file names hold a word code, e.g. `F02_B2_CW85_M5.wav`. `uaspeech_words.csv`
gives the word for each code; all speakers read the same list. Uncommon words (`UW`)
differ between the three recording blocks, so their code includes the block (`B2_UW1`).

The list was taken from the word labels in https://github.com/ffxiong/uaspeech
(F. Xiong, J. Barker, H. Christensen, University of Sheffield; Apache 2.0).

Kept out of training: the speakers in the manifest's test split (M09, M11), and every
word held out by `is_heldout_prompt`, the same rule used for TORGO.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from restoration.data import is_heldout_prompt

WORDS_CSV = Path(__file__).with_name("uaspeech_words.csv")


def load_labelled(manifest: pd.DataFrame) -> pd.DataFrame:
    """Dysarthric UA-Speech rows of the split manifest with `transcription` filled in."""
    df = manifest[
        (manifest["dataset"] == "uaspeech") & (manifest["group"] == "dysarthric")
    ].copy()
    # keep_default_na: pandas would otherwise read a word such as "null" as missing.
    table = pd.read_csv(WORDS_CSV, keep_default_na=False)
    words = dict(zip(table["code"], table["word"], strict=True))
    uncommon = df["word_code"].str.startswith("UW")
    code = df["word_code"].where(~uncommon, df["block"] + "_" + df["word_code"])
    unknown = sorted(set(code) - set(words))
    if unknown:
        raise ValueError(f"UA-Speech codes missing from {WORDS_CSV.name}: {unknown}")
    df["transcription"] = code.map(words)
    return df


def _sample_per_speaker(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    shuffled = df.sample(frac=1.0, random_state=seed)
    return shuffled.groupby("global_speaker_id").head(n).reset_index(drop=True)


def training_clips(
    manifest: pd.DataFrame, per_speaker: int, seed: int = 0
) -> pd.DataFrame:
    """Up to `per_speaker` random clips from each training speaker."""
    df = load_labelled(manifest)
    allowed = df["split"].isin(["train", "val"]) & ~df["transcription"].map(
        is_heldout_prompt
    )
    return _sample_per_speaker(df[allowed], per_speaker, seed)


def unseen_speaker_clips(
    manifest: pd.DataFrame, per_speaker: int = 50, seed: int = 0
) -> pd.DataFrame:
    """Test clips: speakers and words that `training_clips` never returns.

    Digits are left out because Whisper may write "7" for "seven".
    """
    df = load_labelled(manifest)
    allowed = (
        (df["split"] == "test")
        & df["transcription"].map(is_heldout_prompt)
        & ~df["word_code"].str.fullmatch(r"D\d+")
    )
    return _sample_per_speaker(df[allowed], per_speaker, seed)

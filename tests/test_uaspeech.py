"""Unit tests for UA-Speech word labels and the train/test separation."""

import pandas as pd
import pytest

from asr_resynthesis import uaspeech
from restoration.data import is_heldout_prompt


def _manifest() -> pd.DataFrame:
    table = pd.read_csv(uaspeech.WORDS_CSV, keep_default_na=False)
    rows = []
    for spk, split in (("F02", "train"), ("M04", "val"), ("M09", "test")):
        for code in table["code"]:
            block, _, uncommon = code.rpartition("_")
            rows.append(
                {
                    "dataset": "uaspeech",
                    "group": "dysarthric",
                    "global_speaker_id": f"uaspeech_{spk}",
                    "split": split,
                    "block": block or "B1",
                    "word_code": uncommon,
                    "transcription": None,
                }
            )
    other = {**rows[0], "dataset": "torgo", "transcription": "boat"}
    control = {**rows[0], "group": "typical"}
    return pd.DataFrame([*rows, other, control])


def test_word_list_is_complete():
    table = pd.read_csv(uaspeech.WORDS_CSV, keep_default_na=False)
    # 10 digits, 26 letters, 19 commands, 100 common, 3 x 100 uncommon words.
    assert len(table) == table["code"].nunique() == 455
    assert (table["word"].str.strip() != "").all()


def test_labels_depend_on_the_block_only_for_uncommon_words():
    df = uaspeech.load_labelled(_manifest())
    assert set(df["dataset"]) == {"uaspeech"}
    assert set(df["group"]) == {"dysarthric"}
    word = df.set_index(["global_speaker_id", "block", "word_code"])["transcription"]
    assert word["uaspeech_F02", "B1", "CW85"] == "who"
    assert word["uaspeech_F02", "B1", "UW1"] == "naturalization"
    assert word["uaspeech_F02", "B2", "UW1"] == "mouth"


def test_unknown_code_is_an_error():
    manifest = _manifest()
    manifest.loc[0, "word_code"] = "CW999"
    with pytest.raises(ValueError, match="CW999"):
        uaspeech.load_labelled(manifest)


def test_training_and_test_clips_share_no_speaker_or_word():
    train = uaspeech.training_clips(_manifest(), per_speaker=1000)
    test = uaspeech.unseen_speaker_clips(_manifest(), per_speaker=1000)
    assert len(train) and len(test)
    assert set(train["global_speaker_id"]) == {"uaspeech_F02", "uaspeech_M04"}
    assert set(test["global_speaker_id"]) == {"uaspeech_M09"}
    assert not set(train["transcription"]) & set(test["transcription"])
    assert not train["transcription"].map(is_heldout_prompt).any()
    assert not test["word_code"].str.startswith("D").any()


def test_clips_per_speaker_are_limited():
    train = uaspeech.training_clips(_manifest(), per_speaker=20)
    assert train["global_speaker_id"].value_counts().to_dict() == {
        "uaspeech_F02": 20,
        "uaspeech_M04": 20,
    }

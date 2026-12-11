# build_uaspeech_manifest.py
import re
from pathlib import Path

import pandas as pd

FILENAME_PATTERN = re.compile(
    r"^(?P<speaker>[A-Z]{1,2}\d{2})_(?P<block>B\d)_(?P<wordcode>[A-Za-z]+\d*)_(?P<mic>M\d+)\.wav$"
)

ROOT = Path("raw/uaspeech_wav")
FOLDERS = {
    "noisereduced-uaspeech": "dysarthric",
    "noisereduced-uaspeech-control": "control",
}
TARGET_MIC = "M5"  # standard reference channel in UASpeech literature


def parse_filename(fname: str):
    m = FILENAME_PATTERN.match(fname)
    if not m:
        raise ValueError(f"Unrecognized filename pattern: {fname}")
    return m.groupdict()


def infer_gender(speaker_code: str) -> str:
    core = speaker_code[1:] if speaker_code.startswith("C") else speaker_code
    return "female" if core.startswith("F") else "male"


rows = []
skipped_other_mics = 0
for folder_name, group in FOLDERS.items():
    folder = ROOT / folder_name
    for wav_path in folder.rglob("*.wav"):
        parsed = parse_filename(wav_path.name)
        if parsed["mic"] != TARGET_MIC:
            skipped_other_mics += 1
            continue
        rows.append(
            {
                "dataset": "uaspeech",
                "file_path": str(wav_path.relative_to(ROOT.parent.parent)),
                "global_speaker_id": f"uaspeech_{parsed['speaker']}",
                "group": group,
                "gender": infer_gender(parsed["speaker"]),
                "block": parsed["block"],
                "word_code": parsed["wordcode"],
                "mic": parsed["mic"],
                "transcription": None,  # word-code -> text mapping deferred to Conformer stage; not needed for ECAPA
            }
        )

manifest = pd.DataFrame(rows)
manifest.to_csv("manifests/uaspeech_manifest.csv", index=False)

print(
    f"Kept {len(manifest)} {TARGET_MIC} files, skipped {skipped_other_mics} other-mic files"
)
print("\nSpeaker counts:")
print(manifest["global_speaker_id"].value_counts())
print("\nGroup counts:")
print(manifest["group"].value_counts())

all_speakers_found = set(manifest["global_speaker_id"].unique())
missing = 28 - len(all_speakers_found)
print(
    f"\n{missing} speakers missing from {TARGET_MIC}-only manifest"
    if missing
    else f"\nAll 28 speakers present in {TARGET_MIC}"
)

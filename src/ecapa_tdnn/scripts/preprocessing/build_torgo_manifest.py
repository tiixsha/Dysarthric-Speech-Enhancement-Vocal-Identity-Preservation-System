import re

import pandas as pd
from datasets import Audio, load_dataset

SPEAKER_PATTERN = re.compile(
    r"^([A-Z]{1,2}\d{2})_"
)  # e.g. "FC01_1_arrayMic_0066.wav" -> "FC01"


def extract_speaker_code(path: str) -> str:
    match = SPEAKER_PATTERN.match(path)
    if not match:
        raise ValueError(f"Could not extract speaker code from: {path}")
    return match.group(1)


print("Loading TORGO from Hugging Face...")
ds = load_dataset("abnerh/TORGO-database")["train"]
ds = ds.cast_column("audio", Audio(decode=False))  # same workaround as before

rows = []
for i, ex in enumerate(ds):
    path_str = ex["audio"]["path"]
    speaker_code = extract_speaker_code(path_str)

    rows.append(
        {
            "dataset": "torgo",
            "file_path": f"raw/torgo_hf_wav/torgo_hf_{i:05d}.wav",  # matches your earlier extraction naming
            "global_speaker_id": f"torgo_{speaker_code}",
            "group": ex["speech_status"],  # "healthy" or "dysarthria"
            "gender": ex["gender"],
            "duration_sec": ex["duration"],
            "transcription": ex["transcription"],
        }
    )

manifest = pd.DataFrame(rows)
manifest.to_csv("manifests/torgo_manifest.csv", index=False)

print(f"\nSaved manifest with {len(manifest)} rows")
print("\nSpeaker counts:")
print(manifest["global_speaker_id"].value_counts())
print("\nGroup counts:")
print(manifest["group"].value_counts())
print(
    "\nAny group/code mismatches (F/M code but healthy, or FC/MC code but dysarthria)?"
)
mismatch = manifest[
    (
        manifest["global_speaker_id"].str.contains(r"_[FM]C\d\d")
        & (manifest["group"] == "dysarthria")
    )
    | (
        ~manifest["global_speaker_id"].str.contains(r"_[FM]C\d\d")
        & (manifest["group"] == "healthy")
    )
]
print(
    f"{len(mismatch)} mismatched rows"
    + (":" if len(mismatch) else " — good, fully consistent.")
)
if len(mismatch):
    print(mismatch[["global_speaker_id", "group"]].drop_duplicates())

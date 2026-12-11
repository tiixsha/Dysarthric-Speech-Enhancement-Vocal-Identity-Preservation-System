import pandas as pd

manifest = pd.read_csv("manifests/combined_manifest_TRUE_final.csv")
ua = manifest[manifest["dataset"] == "uaspeech"].copy()

print("Actual group values present:", ua["group"].unique())  # sanity check first


def expected_group(speaker_code: str) -> str:
    return "typical" if speaker_code.startswith("C") else "dysarthric"


ua["speaker_only"] = ua["global_speaker_id"].str.replace("uaspeech_", "", regex=False)
ua["expected_group"] = ua["speaker_only"].apply(expected_group)

mismatch = ua[ua["group"] != ua["expected_group"]]
print(
    f"\n{len(mismatch)} mismatched rows"
    + (
        ":"
        if len(mismatch)
        else " — confirmed clean, folder split matches speaker-code convention."
    )
)
if len(mismatch):
    print(mismatch[["global_speaker_id", "group", "expected_group"]].drop_duplicates())

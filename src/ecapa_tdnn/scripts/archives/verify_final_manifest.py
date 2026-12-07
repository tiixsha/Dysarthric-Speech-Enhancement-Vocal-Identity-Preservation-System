# verify_final_manifest.py
import pandas as pd

path = "manifests\combined_manifest_final.csv"  # the one you found
df = pd.read_csv(path)

print(f"Rows: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"\nSpeakers per dataset:")
print(df.groupby("dataset")["global_speaker_id"].nunique())
print(f"\nGroup value counts:")
print(df["group"].value_counts())
print(f"\nAny nulls in key columns?")
print(df[["file_path", "global_speaker_id", "group"]].isnull().sum())
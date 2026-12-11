# find_all_manifest_files.py
from datetime import datetime
from pathlib import Path

import pandas as pd

# Search the whole project tree for any CSV that looks manifest-related
all_csvs = list(Path(".").rglob("*.csv"))

print(f"Found {len(all_csvs)} CSV file(s) total in project tree:\n")

results = []
for f in all_csvs:
    try:
        df = pd.read_csv(f, nrows=5)  # just peek, don't load huge files fully yet
        full_df = pd.read_csv(f)
        cols = list(df.columns)
        ds_counts = (
            full_df["dataset"].value_counts().to_dict() if "dataset" in cols else None
        )
        results.append(
            {
                "path": str(f.resolve()),
                "modified": datetime.fromtimestamp(f.stat().st_mtime),
                "rows": len(full_df),
                "columns": cols,
                "datasets": ds_counts,
            }
        )
    except Exception as e:
        results.append({"path": str(f.resolve()), "error": str(e)})

results.sort(key=lambda r: r.get("modified", datetime.min), reverse=True)
for r in results:
    print(r.get("path"))
    if "error" in r:
        print(f"  COULD NOT READ: {r['error']}\n")
        continue
    print(f"  modified: {r['modified']}")
    print(f"  rows: {r['rows']}")
    print(f"  columns: {r['columns']}")
    print(f"  datasets: {r['datasets']}\n")

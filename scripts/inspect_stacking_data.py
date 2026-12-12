import pandas as pd
from pathlib import Path

DATA_DIR = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/data")
# Find chunk files
chunk_files = sorted(DATA_DIR.rglob("*.parquet"))
print(f"Found {len(chunk_files)} chunk files.")

for cf in chunk_files:
    df = pd.read_parquet(cf, columns=["episode_index", "task_index", "source_id"])
    stacking_df = df[df["task_index"].between(3, 22)]
    if len(stacking_df) > 0:
        print(f"File {cf.name}: found {len(stacking_df)} stacking frames")
        ep_summary = stacking_df.groupby(["task_index", "source_id"])["episode_index"].unique()
        for (t_idx, s_id), eps in ep_summary.items():
            print(f"   Task {t_idx:2d}, Source {s_id}: episodes {eps[:5]} (total {len(eps)})")
        break

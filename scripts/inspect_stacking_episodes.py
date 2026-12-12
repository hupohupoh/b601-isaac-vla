import pandas as pd
from pathlib import Path
import json

DATA_DIR = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/data")
META_TASKS = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/meta/tasks.jsonl")

# Load tasks
tasks = {}
if META_TASKS.exists():
    with open(META_TASKS, "r", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            tasks[t["task_index"]] = t["task"]

print(f"Loaded {len(tasks)} tasks.")
for tid in range(3, 23):
    print(f"Task {tid:2d}: {tasks.get(tid, 'UNKNOWN')}")

chunk_files = sorted(DATA_DIR.rglob("*.parquet"))
print(f"Checking {len(chunk_files)} parquet chunks...")

stacking_records = []
for cf in chunk_files:
    df = pd.read_parquet(cf, columns=["episode_index", "frame_index", "task_index", "source_id"])
    sdf = df[df["task_index"].between(3, 22)]
    if len(sdf) > 0:
        for ep in sdf["episode_index"].unique():
            ep_df = sdf[sdf["episode_index"] == ep]
            tid = ep_df["task_index"].iloc[0]
            sid = ep_df["source_id"].iloc[0]
            stacking_records.append({
                "chunk": cf.parent.name,
                "episode": ep,
                "task_index": tid,
                "task_desc": tasks.get(tid, ""),
                "frames": len(ep_df),
                "source_id": sid
            })

print(f"Found {len(stacking_records)} stacking episodes total.")
df_recs = pd.DataFrame(stacking_records)
print(df_recs.head(10).to_string())
print("\nTask distribution:")
print(df_recs["task_index"].value_counts().sort_index())

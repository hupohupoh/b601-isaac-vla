import pandas as pd
from pathlib import Path
import numpy as np

DATA_DIR = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/data")
# Find chunk-000/file-003.parquet or search
target_file = DATA_DIR / "chunk-000" / "file-003.parquet"
df = pd.read_parquet(target_file)
ep_df = df[df["episode_index"] == 185].sort_values("frame_index")
print(f"Loaded Episode 185 with {len(ep_df)} frames.")

# Print columns
print("Columns:", df.columns.tolist())

# Inspect states and actions
states = np.stack(ep_df["observation.state"].values)
actions = np.stack(ep_df["action"].values)

print(f"State shape: {states.shape}, Action shape: {actions.shape}")
print("State min:", states.min(axis=0))
print("State max:", states.max(axis=0))
print("State mean:", states.mean(axis=0))

# Print frame 0, 50, 150, 250, 350, 450, 540
for f in [0, 50, 150, 200, 250, 300, 350, 400, 450, 500, 540]:
    row = ep_df[ep_df["frame_index"] == f]
    if len(row) > 0:
        s = row["observation.state"].iloc[0]
        a = row["action"].iloc[0]
        print(f"Frame {f:3d}: Gripper State={s[6]:.4f} rad ({np.degrees(s[6]):.1f}°), Gripper Action={a[6]:.4f} rad")
        print(f"          Arm State deg={np.degrees(s[:6]).round(1)}")

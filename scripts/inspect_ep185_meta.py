import pandas as pd
from pathlib import Path

META_DIR = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/meta/episodes")
for p in META_DIR.rglob("*.parquet"):
    df = pd.read_parquet(p)
    ep185 = df[df["episode_index"] == 185]
    if len(ep185) > 0:
        print("Found Episode 185 in", p)
        print(ep185.iloc[0].to_dict())
        break

import pandas as pd

df = pd.read_parquet("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/meta/tasks.parquet")
for task_str, row in df.iterrows():
    print(f"Task {row['task_index']:2d}: {task_str}")

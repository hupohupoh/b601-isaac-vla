"""Offline CPU release audit. Reads scalar parquet columns, never starts training."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from release_dataset import (
    _sampling_plan, _train_stats, load_training_dataset,
    read_release_config, validate_row_identifiers,
)


def check_release(release_root, reader_samples=0):
    config = read_release_config(release_root)
    root = config["root"]
    _train_stats(root)  # Missing training statistics is an error, not a fallback.
    import pyarrow.parquet as pq

    columns = {key: [] for key in ("task_index", "task_id", "source_id", "episode_index", "source_episode_index")}
    files = sorted((root / "dataset/data").rglob("*.parquet"))
    if not files:
        raise ValueError("No local parquet data files")
    for path in files:
        table = pq.read_table(path, columns=list(columns))
        for key in columns:
            columns[key].extend(table[key].to_pylist())
    rows = validate_row_identifiers(columns, config["tasks"])
    if len(rows["task_index"]) != config["info"]["total_frames"]:
        raise ValueError("Parquet row count disagrees with meta/info.json")
    if set(rows["episode_index"]) != set(range(config["info"]["total_episodes"])):
        raise ValueError("Parquet episodes disagree with metadata/splits")
    train_episodes = set(config["splits"]["train_episode_indices"])
    train_indices = [idx for idx, episode in zip(rows["task_index"], rows["episode_index"], strict=True) if episode in train_episodes]
    _, masses = _sampling_plan(train_indices, config["tasks"],
                               config["sampling"].get("source_weights"),
                               config["sampling"].get("task_weights"))
    source_mass = Counter()
    for task in config["tasks"]:
        source_mass[str(task["source_id"])] += masses[task["task_index"]]
    if isinstance(reader_samples, bool) or not isinstance(reader_samples, int) or reader_samples < 0:
        raise ValueError("reader_samples must be a nonnegative integer")
    if reader_samples:
        ds, _ = load_training_dataset(root)
        count = min(reader_samples, len(ds))
        for i in range(count):
            sample = ds[i * (len(ds) - 1) // max(count - 1, 1)]
            for key in ("observation.state", "action", "observation.images.external", "observation.images.wrist"):
                if key not in sample:
                    raise ValueError(f"Official reader sample is missing {key}")
    else:
        count = 0
    return {
        "status": "passed", "total_episodes": config["info"]["total_episodes"],
        "total_frames": len(rows["task_index"]), "task_count": len(config["tasks"]),
        "source_count": len(config["sources"]), "train_episodes": len(train_episodes),
        "val_episodes": len(config["splits"]["val_episode_indices"]),
        "train_frames": len(train_indices), "val_frames": len(rows["task_index"]) - len(train_indices),
        "source_probability_mass": dict(sorted(source_mass.items())),
        "task_probability_mass": {str(idx + 1): mass for idx, mass in masses.items()},
        "reader_samples": count, "training_started": False, "gpu_used": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_root", type=Path)
    parser.add_argument("--reader-samples", type=int, default=0,
                        help="Optionally decode a few training samples with the official local reader")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        result = check_release(args.release_root, args.reader_samples)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(2, f"Release check failed: {type(exc).__name__}: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Offline LeRobot v3 reader and source -> task -> frame weighted sampler.

This file is standalone: copy it into RELEASE/training/. Identifiers in JSON
weights are source_id and task_id (both one-based); frame task_index is zero-based.
Nothing in this module starts training or uses a CUDA device.
"""
from collections import Counter
from collections.abc import Mapping
import json
import math
import operator
import os
from pathlib import Path

MODEL_INPUT_KEYS = (
    "observation.state", "action", "observation.images.external", "observation.images.wrist"
)


def _integer(value, name, minimum=0):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not boolean")
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if number < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return number


def _indices(values, name):
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a one-dimensional integer sequence")
    try:
        return [_integer(value, name) for value in values]
    except TypeError as exc:
        raise ValueError(f"{name} must be a one-dimensional integer sequence") from exc


def _task_table(tasks):
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a nonempty list")
    table = {}
    for task in tasks:
        if not isinstance(task, Mapping):
            raise ValueError("Every task must be an object")
        idx = _integer(task.get("task_index"), "task_index")
        task_id = _integer(task.get("task_id"), "task_id", 1)
        _integer(task.get("source_id"), "source_id", 1)
        if task_id != idx + 1:
            raise ValueError("task_id must equal zero-based task_index + 1")
        if idx in table:
            raise ValueError(f"Duplicate task_index {idx}")
        if not isinstance(task.get("task"), str) or not task["task"].strip():
            raise ValueError("Every task must preserve a nonempty author task sentence")
        table[idx] = task
    if set(table) != set(range(len(table))):
        raise ValueError("task_index must be contiguous from 0")
    return table


def _weights(provided, identifiers, name):
    if provided is None:
        return {identifier: 1.0 for identifier in identifiers}
    if not isinstance(provided, Mapping):
        raise ValueError(f"{name} must map one-based IDs to finite nonnegative weights")
    result = {}
    for key, value in provided.items():
        if isinstance(key, str):
            if not key.isdecimal():
                raise ValueError(f"Invalid {name} identifier {key!r}")
            key = int(key)
        key = _integer(key, f"{name} identifier", 1)
        if key in result:
            raise ValueError(f"Duplicate {name} identifier {key}")
        if isinstance(value, (bool, str, bytes)):
            raise ValueError(f"{name} values must be numeric, not booleans or strings")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid {name} value") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} values must be finite and nonnegative")
        result[key] = value
    if set(result) != set(identifiers):
        raise ValueError(f"{name} must assign exactly all configured IDs; missing/unknown IDs rejected")
    return result


def _sampling_plan(task_indices, tasks, source_weights=None, task_weights=None):
    """Pure CPU/Python probability plan, shared by sampler and check CLI."""
    table = _task_table(tasks)
    indices = _indices(task_indices, "frame task_index")
    if not indices:
        raise ValueError("Cannot sample an empty training frame sequence")
    counts = Counter(indices)
    if set(counts) != set(table):
        raise ValueError("Frame task_index contains unknown tasks or configured tasks with no training frames")
    source_ids = {task["source_id"] for task in table.values()}
    source_w = _weights(source_weights, source_ids, "source_weights")
    task_w = _weights(task_weights, {task["task_id"] for task in table.values()}, "task_weights")
    try:
        source_total = math.fsum(source_w.values())
        task_totals = {
            source: math.fsum(task_w[task["task_id"]] for task in table.values() if task["source_id"] == source)
            for source in source_ids
        }
    except OverflowError as exc:
        raise ValueError("Weight totals must be finite") from exc
    if not math.isfinite(source_total) or source_total <= 0:
        raise ValueError("Source weights must have a finite positive total")
    if any(not math.isfinite(value) or value <= 0 for value in task_totals.values()):
        raise ValueError("Every source must have a finite positive sum of task weights")
    masses = {}
    for idx, task in table.items():
        source = task["source_id"]
        masses[idx] = source_w[source] / source_total * task_w[task["task_id"]] / task_totals[source]
    weights = [masses[idx] / counts[idx] for idx in indices]
    return weights, masses


def build_sampler(task_indices, tasks, source_weights=None, task_weights=None, num_samples=None, seed=42):
    """Return CPU torch WeightedRandomSampler(replacement=True).

    For training frame i belonging to task t of source s:
      P(i) = source_w[s]/sum(source_w) * task_w[t]/sum(task_w in s) / n_frames[t].
    All declared tasks must occur in task_indices. Missing tasks/IDs are errors.
    Explicit zero weights disable sampling; negative/nonfinite weights and a
    zero source total or zero task total within any source are rejected.
    """
    weights, _ = _sampling_plan(task_indices, tasks, source_weights, task_weights)
    num_samples = len(weights) if num_samples is None else _integer(num_samples, "num_samples", 1)
    seed = _integer(seed, "seed")
    if seed >= 2**63:
        raise ValueError("seed must be smaller than 2**63")
    import torch
    from torch.utils.data import WeightedRandomSampler

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.float64, device="cpu"),
        num_samples=num_samples, replacement=True, generator=generator,
    )


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def read_release_config(release_root):
    """Validate local JSON and a complete, disjoint train/validation partition."""
    root = Path(release_root).resolve()
    info = _read_json(root / "dataset/meta/info.json")
    tasks = _read_json(root / "configs/tasks.json")
    table = _task_table(tasks)
    sources = _read_json(root / "configs/sources.json")
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources must be a nonempty list")
    source_ids = [_integer(source.get("source_id"), "source_id", 1) for source in sources]
    if len(set(source_ids)) != len(source_ids) or set(source_ids) != {task["source_id"] for task in tasks}:
        raise ValueError("sources and task assignments must match exactly without duplicate IDs")
    if set(source_ids) != set(range(1, len(source_ids) + 1)):
        raise ValueError("source_id must be contiguous from 1")
    if info.get("fps") != 30 or info.get("codebase_version") != "v3.0":
        raise ValueError("Release must be 30 Hz LeRobot v3.0")
    if info.get("total_tasks") != len(table):
        raise ValueError("meta/info.json total_tasks disagrees with configs/tasks.json")
    total_episodes = _integer(info.get("total_episodes"), "total_episodes", 1)
    _integer(info.get("total_frames"), "total_frames", 1)
    splits = _read_json(root / "configs/splits.json")
    train = _indices(splits.get("train_episode_indices"), "train_episode_indices")
    val = _indices(splits.get("val_episode_indices"), "val_episode_indices")
    if not train or not val or len(set(train)) != len(train) or len(set(val)) != len(val):
        raise ValueError("Train and validation splits must be nonempty and contain no duplicate episodes")
    if set(train) & set(val):
        raise ValueError("Training and validation episodes overlap")
    if set(train) | set(val) != set(range(total_episodes)):
        raise ValueError("Splits must assign every dataset episode exactly once")
    sampling = _read_json(root / "configs/sampling.json")
    if sampling.get("mode") != "source_then_task":
        raise ValueError("sampling.mode must be source_then_task")
    # One representative per task checks JSON weight assignments before loading data.
    _sampling_plan(list(table), tasks, sampling.get("source_weights"), sampling.get("task_weights"))
    return {"root": root, "info": info, "tasks": tasks, "sources": sources,
            "splits": splits, "sampling": sampling}


def _train_stats(root):
    import numpy as np

    raw = _read_json(root / "training/train_stats.json")
    if not isinstance(raw, Mapping) or not all(key in raw for key in ("observation.state", "action")):
        raise ValueError("train_stats.json must contain the training-only feature stats dictionary")
    converted = {}
    for feature, stats in raw.items():
        if not isinstance(stats, Mapping) or not stats:
            raise ValueError(f"Invalid training statistics for {feature}")
        converted[feature] = {}
        for name, values in stats.items():
            array = np.atleast_1d(np.asarray(values))
            if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
                raise ValueError(f"Non-numeric or nonfinite training statistic {feature}/{name}")
            converted[feature][name] = array
    return converted


def _configure_cache(release_root):
    """Keep runtime caches beside, never inside, the portable release by default."""
    cache = Path(release_root).resolve().parent / ".b601_cache"
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache / "datasets"))


def _new_official_dataset(**kwargs):
    # This API intentionally operates offline even when imported after Hub libraries.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import huggingface_hub.constants
    import datasets.config
    # Also handle a caller which imported HF/Datasets before this offline helper.
    huggingface_hub.constants.HF_HOME = os.environ["HF_HOME"]
    huggingface_hub.constants.HF_HUB_CACHE = os.environ.get(
        "HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub")
    )
    datasets.config.HF_DATASETS_CACHE = Path(os.environ["HF_DATASETS_CACHE"])
    huggingface_hub.constants.HF_HUB_OFFLINE = True
    datasets.config.HF_DATASETS_OFFLINE = True
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset("local/b601_portable_release", token=False,
                         force_cache_sync=False, download_videos=False, **kwargs)


def validate_row_identifiers(columns, tasks):
    """Validate auxiliary provenance against the canonical task table."""
    table = _task_table(tasks)
    names = ("task_index", "task_id", "source_id", "episode_index", "source_episode_index")
    try:
        if callable(getattr(columns, "select_columns", None)) and callable(getattr(columns, "with_format", None)):
            # HF Dataset may have a per-item torch transform. Select only scalar
            # provenance and read one NumPy batch, preserving its exact row order.
            columns = columns.select_columns(list(names)).with_format("numpy")[:]
        rows = {name: _indices(columns[name], name) for name in names}
    except KeyError as exc:
        raise ValueError(f"Required scalar provenance column is missing: {exc}") from exc
    if len({len(values) for values in rows.values()}) != 1:
        raise ValueError("Scalar provenance columns have different lengths")
    for idx, task_id, source_id in zip(rows["task_index"], rows["task_id"], rows["source_id"], strict=True):
        if idx not in table or task_id != idx + 1 or source_id != table[idx]["source_id"]:
            raise ValueError("Frame task_index/task_id/source_id does not match configs/tasks.json")
    return rows


def load_training_dataset(release_root, delta_timestamps=None):
    """Return (official LeRobotDataset restricted to train episodes, sampler).

    Stats come exclusively from training/train_stats.json; full-dataset stats
    are replaced on ds.meta before returning. No fallback to all episodes or
    dataset-wide statistics is permitted. The sampler follows selected HF row
    order, not original global frame indices. Dataset provenance scalars remain
    available for audit; pass only MODEL_INPUT_KEYS plus original task text to
    a policy. See the accompanying DataLoader example.
    """
    config = read_release_config(release_root)
    root = config["root"]
    _configure_cache(root)
    stats = _train_stats(root)
    # Avoid constructing a Hub-backed reader for incomplete local metadata.
    for relative in ("dataset/meta/stats.json", "dataset/meta/tasks.parquet"):
        if not (root / relative).is_file():
            raise FileNotFoundError(root / relative)
    train = config["splits"]["train_episode_indices"]
    ds = _new_official_dataset(root=root / "dataset", episodes=list(train),
                               video_backend="pyav", delta_timestamps=delta_timestamps)
    rows = validate_row_identifiers(ds.hf_dataset, config["tasks"])
    if set(rows["episode_index"]) != set(train):
        raise ValueError("Official reader did not return exactly the training episodes; refusing validation leakage")
    sampler = build_sampler(rows["task_index"], config["tasks"],
                            config["sampling"].get("source_weights"),
                            config["sampling"].get("task_weights"))
    ds.meta.stats = stats
    return ds, sampler

"""Pure-Python/NumPy validation, split planning, and stats for real B601 EpisodeStore data.

Handles real-robot capture timestamp jitter (`source_timestamp`) by auditing
inter-frame intervals without fabricating, interpolating, or dropping valid frames.
"""
from __future__ import annotations

import copy
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image

EXPECTED_UNITS = "six_model_rad_gripper_0_closed_1_open"
EXPECTED_CAMERAS = ("front", "wrist")
EXPECTED_JOINT_NAMES = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]


def _finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _image_path(episode_dir: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("Missing relative image path")
    resolved_dir = episode_dir.resolve()
    path = (resolved_dir / relative).resolve()
    if resolved_dir not in path.parents:
        raise ValueError(f"Image path escapes episode directory: {relative!r}")
    return path


def _read_image_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        sig = stream.read(8)
    if not (sig == b"\x89PNG\r\n\x1a\n" or sig.startswith(b"\xff\xd8\xff")):
        raise ValueError(f"Unsupported or corrupt image signature: {path}")
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions {(w, h)} at {path}")
    return (h, w)


def validate_real_episode(
    episode_dir: Path,
    *,
    allow_simulation: bool = False,
    expected_fps: int = 30,
    expected_cameras: tuple[str, ...] = EXPECTED_CAMERAS,
    expected_units: str = EXPECTED_UNITS,
    verify_all_images: bool = True,
) -> dict:
    """Validate one EpisodeStore episode for real-robot training export.

    Unlike `rebot_console.exporter.validate_episode`, `source_timestamp` jitter
    outside `[0.5*T, 1.5*T]` is recorded in `jitter` statistics as an audit
    warning rather than a hard failure, provided `source_timestamp` is finite and
    strictly non-decreasing and the 30 Hz `timestamp` grid + camera sync hold.
    """
    episode_dir = Path(episode_dir)
    errors: list[str] = []
    warnings: list[str] = []

    meta_path = episode_dir / "meta.json"
    frames_path = episode_dir / "frames.jsonl"
    if not meta_path.is_file() or not frames_path.is_file():
        return {
            "id": episode_dir.name,
            "valid": False,
            "errors": [f"Missing meta.json or frames.jsonl in {episode_dir}"],
            "warnings": [],
            "frame_count": 0,
            "jitter": {},
        }

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ep_id = meta.get("id", episode_dir.name)

    if meta.get("status") not in ("finished", "interrupted"):
        errors.append(f"Invalid status: {meta.get('status')!r}")
    elif meta.get("status") == "interrupted":
        warnings.append("Episode status is 'interrupted' (reviewed as approved)")

    if meta.get("success") is not True or meta.get("review_status") != "approved":
        errors.append("Episode must have success=True and review_status='approved'")

    sim = meta.get("simulation")
    if type(sim) is not bool:
        errors.append("Missing boolean simulation flag")
    elif sim and not allow_simulation:
        errors.append("Simulation episode rejected in real-robot pipeline (pass --allow-simulation to override)")

    kind = meta.get("collection_kind")
    if kind not in ("teaching", "replay"):
        errors.append(f"Invalid collection_kind: {kind!r}")

    fps = meta.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps != expected_fps:
        errors.append(f"Expected fps={expected_fps}, got {fps!r}")
        fps = expected_fps
    period = 1.0 / float(fps)

    units = meta.get("units")
    if units != expected_units:
        errors.append(f"Expected units={expected_units!r}, got {units!r}")

    cams = tuple(sorted(meta.get("camera_names") or []))
    if cams != tuple(sorted(expected_cameras)):
        errors.append(f"Expected cameras={list(sorted(expected_cameras))}, got {meta.get('camera_names')!r}")

    task = meta.get("task")
    if not isinstance(task, str) or not task.strip():
        errors.append("Task prompt must be a non-empty string")

    with frames_path.open(encoding="utf-8") as stream:
        frames = [json.loads(line) for line in stream if line.strip()]
    min_frames = 2 if kind == "teaching" else 1
    if len(frames) < min_frames:
        errors.append(f"Need at least {min_frames} frames, got {len(frames)}")
    if meta.get("frame_count") != len(frames):
        errors.append(f"meta.frame_count={meta.get('frame_count')} != len(frames)={len(frames)}")

    prev_ts = None
    prev_src = None
    src_dts: list[float] = []
    jitter_out_of_band = 0
    shapes: dict[str, tuple[int, int]] = {}

    for idx, frame in enumerate(frames):
        try:
            state = frame.get("state")
            if not isinstance(state, list) or len(state) != 7:
                raise ValueError("state must be a 7-element list")
            [_finite(v, f"state[{j}]") for j, v in enumerate(state)]
            if kind == "replay":
                action = frame.get("action")
                if not isinstance(action, list) or len(action) != 7:
                    raise ValueError("action must be a 7-element list")
                [_finite(v, f"action[{j}]") for j, v in enumerate(action)]
            gt = _finite(frame.get("gripper_target"), "gripper_target")
            if not 0.0 <= gt <= 1.0:
                raise ValueError(f"gripper_target {gt} out of [0, 1]")
            if frame.get("feedback_valid") is not True:
                raise ValueError("feedback_valid is not True")
            ts = _finite(frame.get("timestamp"), "timestamp")
            if ts < 0:
                raise ValueError("negative timestamp")
            if prev_ts is not None and abs((ts - prev_ts) - period) > period * 0.1 + 1e-8:
                raise ValueError(f"timestamp grid drift at frame {idx}: dt={ts - prev_ts:.6f}")
            prev_ts = ts

            if "source_timestamp" in frame and frame["source_timestamp"] is not None:
                st = _finite(frame["source_timestamp"], "source_timestamp")
                if prev_src is not None:
                    dt_src = st - prev_src
                    if dt_src <= 0:
                        raise ValueError(f"non-increasing source_timestamp at frame {idx}: dt={dt_src}")
                    src_dts.append(dt_src)
                    if not (0.5 * period <= dt_src <= 1.5 * period):
                        jitter_out_of_band += 1
                prev_src = st

            imgs = frame.get("images") or {}
            cam_ts = frame.get("camera_timestamps") or {}
            if set(imgs) != set(cams) or set(cam_ts) != set(cams):
                raise ValueError(f"camera keys mismatch at frame {idx}")
            for cam in cams:
                ct = _finite(cam_ts.get(cam), f"camera_timestamps.{cam}")
                if abs(ct - ts) > period + 1e-8:
                    raise ValueError(f"camera {cam} desync at frame {idx}: |{ct}-{ts}| > {period}")
                img_path = _image_path(episode_dir, imgs[cam])
                if not img_path.is_file():
                    raise FileNotFoundError(f"Missing image {img_path}")
                if verify_all_images or idx in (0, len(frames) - 1):
                    hw = _read_image_size(img_path)
                    if cam in shapes and shapes[cam] != hw:
                        raise ValueError(f"Inconsistent image resolution for {cam}: {shapes[cam]} vs {hw}")
                    shapes[cam] = hw
        except Exception as exc:
            errors.append(f"frame {idx}: {exc}")
            if len(errors) >= 10:
                errors.append("... truncated after 10 frame errors")
                break

    if jitter_out_of_band > 0:
        warnings.append(
            f"{jitter_out_of_band} source_timestamp intervals outside [0.5T, 1.5T] "
            f"(min={min(src_dts):.5f}s, max={max(src_dts):.5f}s)"
        )

    jitter = {
        "intervals": len(src_dts),
        "out_of_band_count": jitter_out_of_band,
        "min_dt_s": float(min(src_dts)) if src_dts else None,
        "max_dt_s": float(max(src_dts)) if src_dts else None,
        "p99_dt_s": float(np.quantile(src_dts, 0.99)) if src_dts else None,
    }
    return {
        "id": ep_id,
        "dir_name": episode_dir.name,
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "meta": meta,
        "frame_count": len(frames),
        "labeled_frame_count": len(frames) - (1 if kind == "teaching" and frames else 0),
        "camera_shapes": {cam: [hw[0], hw[1], 3] for cam, hw in shapes.items()},
        "jitter": jitter,
    }


def labeled_frames(meta: dict, frames: list[dict]) -> list[dict]:
    """Match `rebot_console.exporter.labeled_frames`: next arm state[:6] + current gripper_target."""
    kind = meta["collection_kind"]
    if kind == "replay":
        return copy.deepcopy(frames)
    if kind != "teaching":
        raise ValueError(f"Unsupported collection_kind: {kind!r}")
    if len(frames) < 2:
        raise ValueError("Teaching episode needs at least 2 frames")
    out = copy.deepcopy(frames[:-1])
    for idx, frame in enumerate(out):
        frame["action"] = [float(v) for v in frames[idx + 1]["state"][:6]] + [float(frame["gripper_target"])]
    return out


def discover_real_episodes(
    episodes_root: Path,
    *,
    allow_simulation: bool = False,
    expected_fps: int = 30,
    verify_all_images: bool = True,
    limit: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Scan and validate all episode directories under `episodes_root`."""
    root = Path(episodes_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Episodes root does not exist: {root}")
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").is_file())
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        dirs = dirs[:limit]
    valid: list[dict] = []
    invalid: list[dict] = []
    for d in dirs:
        rep = validate_real_episode(
            d,
            allow_simulation=allow_simulation,
            expected_fps=expected_fps,
            verify_all_images=verify_all_images,
        )
        rep["path"] = d
        (valid if rep["valid"] else invalid).append(rep)
    return valid, invalid


def _source_group_key(meta: dict) -> str:
    return str(meta.get("source_demo_id") or meta["id"])


def plan_real_split(episodes: list[dict], val_fraction: float = 0.2, seed: int = 42) -> dict:
    """Lineage-safe, task-stratified train/validation split grouped by `source_demo_id`.

    No two segments sharing a `source_demo_id` are ever placed in different splits.
    Selects validation groups so every task appearing in >=2 source groups has at
    least one training episode and at least one validation episode.
    """
    if isinstance(val_fraction, bool) or not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    if not episodes:
        raise ValueError("No episodes to split")

    groups: dict[str, list[int]] = defaultdict(list)
    ep_tasks: list[str] = []
    for idx, ep in enumerate(episodes):
        meta = ep["meta"] if "meta" in ep else ep
        groups[_source_group_key(meta)].append(idx)
        ep_tasks.append(meta["task"].strip())

    if len(groups) < 2:
        raise ValueError("Need at least 2 distinct source_demo_id groups for a leakage-free split")

    all_tasks = sorted(set(ep_tasks))
    task_group_counts: dict[str, int] = {
        t: sum(1 for g_idxs in groups.values() if any(ep_tasks[i] == t for i in g_idxs))
        for t in all_tasks
    }
    must_cover_in_both = {t for t, c in task_group_counts.items() if c >= 2}

    def order_key(source_id: str) -> str:
        return hashlib.sha256(f"{seed}:{source_id}".encode("utf-8")).hexdigest()

    ordered_groups = sorted(groups, key=order_key)
    target_val_groups = max(1, min(len(ordered_groups) - 1, round(len(ordered_groups) * val_fraction)))

    # Pick validation groups: prioritize groups covering tasks not yet in val while
    # ensuring remaining train groups still cover every task in must_cover_in_both.
    val_groups: list[str] = []
    covered_val: set[str] = set()
    remaining = list(ordered_groups)

    def remaining_train_covers_all(candidate_val: set[str]) -> bool:
        train_tasks = {
            ep_tasks[i]
            for g, idxs in groups.items()
            if g not in candidate_val
            for i in idxs
        }
        return must_cover_in_both.issubset(train_tasks)

    while len(val_groups) < target_val_groups and remaining:
        best = None
        best_score = (-1, "")
        for g in remaining:
            cand_set = set(val_groups) | {g}
            if not remaining_train_covers_all(cand_set):
                continue
            g_tasks = {ep_tasks[i] for i in groups[g]}
            new_tasks = len((g_tasks & must_cover_in_both) - covered_val)
            score = (new_tasks, -ordered_groups.index(g))
            if score > best_score:
                best_score = score
                best = g
        if best is None:
            break
        val_groups.append(best)
        covered_val.update(ep_tasks[i] for i in groups[best])
        remaining.remove(best)

    if not val_groups:
        raise ValueError("Could not form a non-empty validation split without dropping task coverage")

    val_group_set = set(val_groups)
    train_indices = sorted(i for g, idxs in groups.items() if g not in val_group_set for i in idxs)
    val_indices = sorted(i for g in val_groups for i in groups[g])

    if not train_indices or not val_indices:
        raise ValueError("Train and validation splits must both be non-empty")

    train_tasks = {ep_tasks[i] for i in train_indices}
    val_tasks = {ep_tasks[i] for i in val_indices}
    missing_train = sorted(must_cover_in_both - train_tasks)
    missing_val = sorted(must_cover_in_both - val_tasks)
    if missing_train or missing_val:
        raise ValueError(f"Split missing task coverage: train={missing_train}, val={missing_val}")

    return {
        "seed": seed,
        "val_fraction": val_fraction,
        "method": "source_demo_id-grouped task-stratified split (zero lineage leakage)",
        "total_source_groups": len(groups),
        "val_source_groups": sorted(val_groups),
        "train_source_groups": sorted(g for g in groups if g not in val_group_set),
        "train_episode_indices": train_indices,
        "val_episode_indices": val_indices,
    }


def feature_stats(values: np.ndarray) -> dict:
    """Compute LeRobot v3 feature statistics (min, max, mean, std, count, q01..q99)."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return {
        "min": x.min(axis=0).tolist(),
        "max": x.max(axis=0).tolist(),
        "mean": x.mean(axis=0).tolist(),
        "std": x.std(axis=0).tolist(),
        "count": [int(len(x))],
        **{f"q{q:02d}": np.quantile(x, q / 100.0, axis=0).tolist() for q in (1, 10, 50, 90, 99)},
    }


def make_image_accumulator() -> dict:
    return {
        "frames": 0,
        "pixels": 0,
        "sum": np.zeros(3, dtype=np.float64),
        "sum2": np.zeros(3, dtype=np.float64),
        "hist": np.zeros((3, 256), dtype=np.int64),
    }


def add_image_sample(acc: dict, rgb: np.ndarray) -> None:
    """Accumulate stride-4 RGB statistics matching `process_datasets_30hz.py`."""
    x = rgb[::4, ::4].reshape(-1, 3)
    acc["frames"] += 1
    acc["pixels"] += len(x)
    acc["sum"] += x.sum(axis=0, dtype=np.float64)
    acc["sum2"] += np.square(x.astype(np.float64)).sum(axis=0)
    for c in range(3):
        acc["hist"][c] += np.bincount(x[:, c], minlength=256)


def finish_image_stats(acc: dict) -> dict:
    if not acc["frames"]:
        raise ValueError("No image samples accumulated")
    h = acc["hist"]
    mean = acc["sum"] / acc["pixels"] / 255.0
    std = np.sqrt(np.maximum(0.0, acc["sum2"] / acc["pixels"] / (255.0 ** 2) - mean ** 2))
    shape311 = lambda arr: np.asarray(arr, dtype=np.float64).reshape(3, 1, 1).tolist()
    return {
        "min": shape311([np.flatnonzero(v)[0] / 255.0 for v in h]),
        "max": shape311([np.flatnonzero(v)[-1] / 255.0 for v in h]),
        "mean": shape311(mean),
        "std": shape311(std),
        "count": [int(acc["frames"])],
        **{
            f"q{q:02d}": shape311(
                [np.searchsorted(np.cumsum(v), max(1, math.ceil(acc["pixels"] * q / 100.0))) / 255.0 for v in h]
            )
            for q in (1, 10, 50, 90, 99)
        },
    }

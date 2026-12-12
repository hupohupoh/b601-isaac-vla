"""Validate real B601 EpisodeStore episodes and build a portable LeRobot v3 release.

Supports:
1. `--validate-only`: pure-Python + Pillow preflight (runs anywhere, including Windows
   without pyarrow/av/lerobot) producing full split, task, and jitter audit JSON.
2. Full release build: encodes H.264 30 Hz MP4 videos via PyAV (no `ffmpeg` binary
   required), writes LeRobot v3.0 parquet/metadata, computes train-only statistics,
   and optionally verifies offline `LeRobotDataset` reads (`--verify-reader`).
"""
from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from b601_vla.real_episodes import (  # noqa: E402
    EXPECTED_CAMERAS,
    EXPECTED_JOINT_NAMES,
    EXPECTED_UNITS,
    add_image_sample,
    discover_real_episodes,
    feature_stats,
    finish_image_stats,
    labeled_frames,
    make_image_accumulator,
    plan_real_split,
)


def _write_json(path: Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_frames(episode_dir: Path) -> list[dict]:
    with (episode_dir / "frames.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _resolve_target_size(src_hw: tuple[int, int], width: int | None, height: int | None) -> tuple[int, int]:
    src_h, src_w = src_hw
    if width in (None, 0) and height in (None, 0):
        if src_w % 2 or src_h % 2:
            raise ValueError(f"H.264 yuv420p requires even native dimensions, got {src_w}x{src_h}")
        return (src_h, src_w)
    if width is None or height is None or width <= 0 or height <= 0:
        raise ValueError("Specify both positive --video-width and --video-height, or 0 for native resolution")
    if width % 2 or height % 2:
        raise ValueError("H.264 yuv420p requires even --video-width and --video-height")
    return (height, width)


def _write_release_reader_assets(output: Path) -> None:
    """Copy portable training reader/checker tailored for real `front` & `wrist` cameras."""
    candidates = [
        PROJECT / "portable_release_assets/training",
        PROJECT / "datasets/b601_dataset_v1/training",
    ]
    src_dir = next((p for p in candidates if (p / "release_dataset.py").is_file() and (p / "check_release.py").is_file()), None)
    if src_dir is None:
        raise FileNotFoundError(f"Could not locate release_dataset.py and check_release.py in {candidates}")
    dest_dir = output / "training"
    dest_dir.mkdir(parents=True, exist_ok=True)

    release_src = (src_dir / "release_dataset.py").read_text(encoding="utf-8")
    release_src = release_src.replace(
        '"observation.images.external"', '"observation.images.front"'
    ).replace("local/b601_portable_release", "local/b601_real_release")
    (dest_dir / "release_dataset.py").write_text(release_src, encoding="utf-8")

    check_src = (src_dir / "check_release.py").read_text(encoding="utf-8")
    check_src = check_src.replace('"observation.images.external"', '"observation.images.front"')
    (dest_dir / "check_release.py").write_text(check_src, encoding="utf-8")

    for extra in ("README.md", "requirements-release.txt"):
        if (src_dir / extra).is_file():
            shutil.copy2(src_dir / extra, dest_dir / extra)


def build_summary(valid: list[dict], invalid: list[dict], split: dict | None) -> dict:
    tasks = sorted({ep["meta"]["task"].strip() for ep in valid})
    task_counts = {t: sum(1 for ep in valid if ep["meta"]["task"].strip() == t) for t in tasks}
    jitter_total = sum(ep["jitter"]["out_of_band_count"] for ep in valid)
    resolutions = sorted({(cam, tuple(shape)) for ep in valid for cam, shape in ep["camera_shapes"].items()})
    return {
        "valid_episodes": len(valid),
        "invalid_episodes": len(invalid),
        "invalid_details": [{"id": ep["id"], "errors": ep["errors"]} for ep in invalid],
        "total_raw_frames": sum(ep["frame_count"] for ep in valid),
        "total_labeled_frames": sum(ep["labeled_frame_count"] for ep in valid),
        "task_count": len(tasks),
        "task_episode_counts": task_counts,
        "resolutions": [[cam, list(shape)] for cam, shape in resolutions],
        "source_timestamp_out_of_band_total": jitter_total,
        "split": split,
    }


def _aggregate_image_stats(episode_rows: list[dict], key: str) -> dict:
    counts = np.array([r[f"stats/{key}/count"][0] for r in episode_rows], dtype=float)
    means = np.array([r[f"stats/{key}/mean"] for r in episode_rows])
    stds = np.array([r[f"stats/{key}/std"] for r in episode_rows])
    weights = counts.reshape((-1, 1, 1, 1)) / counts.sum()
    mean = (weights * means).sum(axis=0)
    variance = (weights * (stds ** 2 + (means - mean) ** 2)).sum(axis=0)
    out = {
        "min": np.min([r[f"stats/{key}/min"] for r in episode_rows], axis=0).tolist(),
        "max": np.max([r[f"stats/{key}/max"] for r in episode_rows], axis=0).tolist(),
        "mean": mean.tolist(),
        "std": np.sqrt(np.maximum(variance, 0.0)).tolist(),
        "count": [int(counts.sum())],
    }
    for q in (1, 10, 50, 90, 99):
        qkey = f"q{q:02d}"
        if f"stats/{key}/{qkey}" in episode_rows[0]:
            # Weighted average across episode quantiles matches LeRobot's approximate merge.
            qvals = np.array([r[f"stats/{key}/{qkey}"] for r in episode_rows])
            out[qkey] = (weights * qvals).sum(axis=0).tolist()
    return out


def convert_to_release(args: argparse.Namespace) -> dict:
    valid, invalid = discover_real_episodes(
        args.episodes_root,
        allow_simulation=args.allow_simulation,
        expected_fps=30,
        verify_all_images=not args.fast_image_check,
        limit=args.episode_limit,
    )
    if invalid:
        summary = build_summary(valid, invalid, None)
        if args.report_json:
            _write_json(args.report_json, summary)
        raise ValueError(
            f"Refusing export: {len(invalid)} invalid episodes (first: {invalid[0]['id']}: {invalid[0]['errors']})"
        )
    if not valid:
        raise ValueError(f"No episodes found in {args.episodes_root}")

    split = plan_real_split(valid, val_fraction=args.val_fraction, seed=args.seed)
    summary = build_summary(valid, invalid, split)
    if args.report_json:
        _write_json(args.report_json, summary)
    if args.validate_only:
        return summary

    # Import heavy release dependencies only for full build.
    import av
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    final_output = args.output.resolve()
    staging = final_output.parent / (final_output.name + ".incomplete")
    if staging.exists():
        shutil.rmtree(staging)
    if final_output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists (pass --overwrite to replace): {final_output}")
    dataset_dir = staging / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Confirm uniform source camera geometry across all episodes.
    source_shapes = {}
    target_shapes = {}
    for cam in EXPECTED_CAMERAS:
        cams_hw = {(ep["camera_shapes"][cam][0], ep["camera_shapes"][cam][1]) for ep in valid}
        if len(cams_hw) != 1:
            raise ValueError(f"Inconsistent camera {cam} sizes across episodes: {cams_hw}")
        src_hw = cams_hw.pop()
        source_shapes[cam] = src_hw
        target_shapes[cam] = _resolve_target_size(src_hw, args.video_width, args.video_height)

    unique_tasks = sorted({ep["meta"]["task"].strip() for ep in valid})
    task_to_index = {task: idx for idx, task in enumerate(unique_tasks)}
    tasks_cfg = [
        {
            "task_id": idx + 1,
            "task_index": idx,
            "task": task,
            "source_id": 1,
            "repo_id": f"local/{args.source_name}",
        }
        for idx, task in enumerate(unique_tasks)
    ]

    # Open PyAV H.264 encoders for front & wrist continuous shard videos.
    video_writers = {}
    video_streams = {}
    video_paths = {}
    global_img_acc = {cam: make_image_accumulator() for cam in EXPECTED_CAMERAS}
    for cam in EXPECTED_CAMERAS:
        key = f"observation.images.{cam}"
        rel = Path(f"videos/{key}/chunk-000/file-000.mp4")
        dest = dataset_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        h, w = target_shapes[cam]
        container = av.open(str(dest), mode="w")
        stream = container.add_stream("libx264", rate=30)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 30)
        stream.options = {"crf": str(args.crf), "preset": args.preset, "movflags": "+faststart"}
        video_writers[cam] = container
        video_streams[cam] = stream
        video_paths[cam] = rel

    columns = {
        "observation.state": [],
        "action": [],
        "timestamp": [],
        "frame_index": [],
        "episode_index": [],
        "index": [],
        "task_index": [],
        "task_id": [],
        "source_id": [],
        "source_episode_index": [],
    }
    episode_rows = []
    manifest_episodes = []
    jitter_audit = []
    global_frame_idx = 0
    video_pts = {cam: 0 for cam in EXPECTED_CAMERAS}

    try:
        for ep_idx, ep in enumerate(valid):
            meta = ep["meta"]
            raw_frames = _load_frames(ep["path"])
            rows = labeled_frames(meta, raw_frames)
            n = len(rows)
            task_str = meta["task"].strip()
            t_idx = task_to_index[task_str]
            t_id = t_idx + 1

            states = np.asarray([r["state"] for r in rows], dtype=np.float32)
            actions = np.asarray([r["action"] for r in rows], dtype=np.float32)
            timestamps = (np.arange(n, dtype=np.float64) / 30.0).astype(np.float32)
            frame_indices = np.arange(n, dtype=np.int64)
            ep_indices = np.full(n, ep_idx, dtype=np.int64)
            global_indices = np.arange(global_frame_idx, global_frame_idx + n, dtype=np.int64)
            task_indices = np.full(n, t_idx, dtype=np.int64)
            task_ids = np.full(n, t_id, dtype=np.int64)
            source_ids = np.ones(n, dtype=np.int64)
            src_ep_indices = np.full(n, ep_idx, dtype=np.int64)

            ep_cols = {
                "observation.state": states,
                "action": actions,
                "timestamp": timestamps,
                "frame_index": frame_indices,
                "episode_index": ep_indices,
                "index": global_indices,
                "task_index": task_indices,
                "task_id": task_ids,
                "source_id": source_ids,
                "source_episode_index": src_ep_indices,
            }
            for col_name, arr in ep_cols.items():
                columns[col_name].extend(arr.tolist())

            ep_row = {
                "episode_index": ep_idx,
                "tasks": [task_str],
                "length": n,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": global_frame_idx,
                "dataset_to_index": global_frame_idx + n,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                "task_id": t_id,
                "source_id": 1,
                "source_episode_index": ep_idx,
            }
            for col_name, arr in ep_cols.items():
                for stat_name, stat_val in feature_stats(arr).items():
                    ep_row[f"stats/{col_name}/{stat_name}"] = stat_val

            ep_img_acc = {cam: make_image_accumulator() for cam in EXPECTED_CAMERAS}
            for cam in EXPECTED_CAMERAS:
                key = f"observation.images.{cam}"
                from_ts = video_pts[cam] / 30.0
                target_h, target_w = target_shapes[cam]
                stream = video_streams[cam]
                container = video_writers[cam]

                for frame_row in rows:
                    img_path = ep["path"] / frame_row["images"][cam]
                    with Image.open(img_path) as im:
                        rgb_img = im.convert("RGB")
                        if rgb_img.size != (target_w, target_h):
                            rgb_img = rgb_img.resize((target_w, target_h), Image.Resampling.BILINEAR)
                        rgb_np = np.asarray(rgb_img, dtype=np.uint8)
                    add_image_sample(ep_img_acc[cam], rgb_np)
                    add_image_sample(global_img_acc[cam], rgb_np)

                    av_frame = av.VideoFrame.from_ndarray(rgb_np, format="rgb24")
                    av_frame.pts = video_pts[cam]
                    av_frame.time_base = Fraction(1, 30)
                    for packet in stream.encode(av_frame):
                        container.mux(packet)
                    video_pts[cam] += 1

                to_ts = video_pts[cam] / 30.0
                ep_row[f"videos/{key}/chunk_index"] = 0
                ep_row[f"videos/{key}/file_index"] = 0
                ep_row[f"videos/{key}/from_timestamp"] = from_ts
                ep_row[f"videos/{key}/to_timestamp"] = to_ts
                for stat_name, stat_val in finish_image_stats(ep_img_acc[cam]).items():
                    ep_row[f"stats/{key}/{stat_name}"] = stat_val

            episode_rows.append(ep_row)
            manifest_episodes.append({
                "episode_index": ep_idx,
                "id": ep["id"],
                "source_demo_id": meta.get("source_demo_id"),
                "task": task_str,
                "task_id": t_id,
                "collection_kind": meta["collection_kind"],
                "raw_frames": ep["frame_count"],
                "labeled_frames": n,
                "split": "validation" if ep_idx in set(split["val_episode_indices"]) else "train",
            })
            jitter_audit.append({
                "episode_index": ep_idx,
                "id": ep["id"],
                "warnings": ep["warnings"],
                **ep["jitter"],
            })
            global_frame_idx += n
            if (ep_idx + 1) % 10 == 0 or ep_idx + 1 == len(valid):
                print(f"CONVERTED {ep_idx + 1}/{len(valid)} episodes ({global_frame_idx} labeled frames)", flush=True)

        for cam in EXPECTED_CAMERAS:
            stream = video_streams[cam]
            container = video_writers[cam]
            for packet in stream.encode():
                container.mux(packet)
            container.close()
    except Exception:
        for container in video_writers.values():
            try:
                container.close()
            except Exception:
                pass
        raise

    # Verify encoded video frame counts and FPS using PyAV.
    video_info = {}
    for cam in EXPECTED_CAMERAS:
        rel = video_paths[cam]
        with av.open(str(dataset_dir / rel)) as c:
            s = c.streams.video[0]
            decoded_count = sum(1 for _ in c.decode(video=0))
            if decoded_count != global_frame_idx:
                raise ValueError(f"Encoded video {rel} has {decoded_count} frames, expected {global_frame_idx}")
            video_info[cam] = {
                "codec": s.codec_context.name,
                "width": int(s.width),
                "height": int(s.height),
                "fps": int(round(float(s.average_rate))),
                "frames": decoded_count,
            }

    # Write main numeric data parquet.
    pa_fields = {}
    for col_name, values in columns.items():
        if col_name in ("observation.state", "action"):
            pa_fields[col_name] = pa.array(np.asarray(values, dtype=np.float32).tolist(), type=pa.list_(pa.float32()))
        elif col_name == "timestamp":
            pa_fields[col_name] = pa.array(values, type=pa.float32())
        else:
            pa_fields[col_name] = pa.array(values, type=pa.int64())
    data_parquet = dataset_dir / "data/chunk-000/file-000.parquet"
    data_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(pa_fields), data_parquet)

    # Write episodes parquet & tasks parquet.
    ep_parquet = dataset_dir / "meta/episodes/chunk-000/file-000.parquet"
    ep_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(episode_rows), ep_parquet)

    tasks_df = pd.DataFrame(
        {"task_index": [t["task_index"] for t in tasks_cfg]},
        index=pd.Index([t["task"] for t in tasks_cfg], name="task"),
    )
    tasks_df.to_parquet(dataset_dir / "meta/tasks.parquet")

    # Compute global and train-only statistics (no validation leakage).
    all_stats = {
        col_name: feature_stats(
            np.asarray(values, dtype=np.float64)
            if col_name in ("observation.state", "action")
            else np.asarray(values, dtype=np.float64)[:, None]
        )
        for col_name, values in columns.items()
    }
    for cam in EXPECTED_CAMERAS:
        key = f"observation.images.{cam}"
        all_stats[key] = finish_image_stats(global_img_acc[cam])

    train_ep_set = set(split["train_episode_indices"])
    train_mask = np.isin(np.asarray(columns["episode_index"], dtype=np.int64), sorted(train_ep_set))
    train_stats = {
        key: feature_stats(np.asarray(columns[key], dtype=np.float64)[train_mask])
        for key in ("observation.state", "action")
    }
    train_ep_rows = [r for r in episode_rows if r["episode_index"] in train_ep_set]
    for cam in EXPECTED_CAMERAS:
        key = f"observation.images.{cam}"
        train_stats[key] = _aggregate_image_stats(train_ep_rows, key)

    features = {
        "action": {"dtype": "float32", "shape": [7], "names": EXPECTED_JOINT_NAMES},
        "observation.state": {"dtype": "float32", "shape": [7], "names": EXPECTED_JOINT_NAMES},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "task_id": {"dtype": "int64", "shape": [1], "names": None},
        "source_id": {"dtype": "int64", "shape": [1], "names": None},
        "source_episode_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for cam in EXPECTED_CAMERAS:
        th, tw = target_shapes[cam]
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": [th, tw, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": th,
                "video.width": tw,
                "video.pix_fmt": "yuv420p",
                "video.fps": 30,
                "video.channels": 3,
                "video.is_depth_map": False,
                "has_audio": False,
                "video.codecs": [video_info[cam]["codec"]],
            },
        }

    info = {
        "codebase_version": "v3.0",
        "robot_type": "rebot_b601_dm_48v",
        "total_episodes": len(valid),
        "total_frames": global_frame_idx,
        "total_tasks": len(tasks_cfg),
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": 30,
        "splits": {"train": f"0:{len(valid)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }

    _write_json(dataset_dir / "meta/info.json", info)
    _write_json(dataset_dir / "meta/stats.json", all_stats)

    for t in tasks_cfg:
        t["episodes"] = [m["episode_index"] for m in manifest_episodes if m["task_id"] == t["task_id"]]
        t["frame_count"] = int(sum(m["labeled_frames"] for m in manifest_episodes if m["task_id"] == t["task_id"]))

    _write_json(staging / "configs/tasks.json", tasks_cfg)
    _write_json(
        staging / "configs/sources.json",
        [
            {
                "source_id": 1,
                "repo_id": f"local/{args.source_name}",
                "simulation": False,
                "episodes": len(valid),
                "frames": global_frame_idx,
                "task_ids": [t["task_id"] for t in tasks_cfg],
                "units": EXPECTED_UNITS,
                "cameras": list(EXPECTED_CAMERAS),
            }
        ],
    )
    _write_json(staging / "configs/splits.json", split)
    _write_json(
        staging / "configs/sampling.json",
        {
            "mode": "source_then_task",
            "source_weights": {"1": 1.0},
            "task_weights": {str(t["task_id"]): 1.0 for t in tasks_cfg},
            "replacement": True,
            "scope": "training episodes only",
            "frame_policy": "uniform frames within each task",
        },
    )
    _write_json(staging / "training/train_stats.json", train_stats)
    _write_release_reader_assets(staging)

    _write_json(staging / "provenance/capture_jitter_audit.json", jitter_audit)
    _write_json(staging / "provenance/episode_manifest.json", manifest_episodes)
    _write_json(
        staging / "provenance/source_contract.json",
        {
            "robot": "b601_dm_48v",
            "simulation": False,
            "episodes_root": str(Path(args.episodes_root).resolve()),
            "units": EXPECTED_UNITS,
            "gripper_polarity": {"closed": 0.0, "open": 1.0},
            "action_labeling": "teaching: next arm state[:6] + current gripper_target (last frame dropped); replay: effective action",
            "source_video_sizes": {cam: list(hw) for cam, hw in source_shapes.items()},
            "release_video_sizes": {cam: list(hw) for cam, hw in target_shapes.items()},
            "fps": 30,
            "video_info": video_info,
        },
    )
    _write_json(staging / "checks/build_summary.json", summary)

    if final_output.exists():
        shutil.rmtree(final_output)
    staging.rename(final_output)

    if args.verify_reader:
        verify_release_reader(final_output)

    return {**summary, "release_root": str(final_output), "video_info": video_info}


def verify_release_reader(release_root: Path) -> dict:
    """Offline check using `release_dataset.py` and `LeRobotDataset` with PyAV."""
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    sys.path.insert(0, str(release_root / "training"))
    import release_dataset  # noqa: E402
    from check_release import check_release  # noqa: E402

    res = check_release(release_root, reader_samples=4)
    delta = {"action": [i / 30.0 for i in range(50)]}
    ds, _ = release_dataset.load_training_dataset(release_root, delta_timestamps=delta)
    info = json.loads((release_root / "dataset/meta/info.json").read_text(encoding="utf-8"))
    sample = ds[0]
    assert tuple(sample["observation.state"].shape) == (7,)
    assert tuple(sample["action"].shape) == (50, 7)
    video_shapes = {}
    for cam in EXPECTED_CAMERAS:
        key = f"observation.images.{cam}"
        expected_hw = tuple(info["features"][key]["shape"][:2])
        assert key in sample and tuple(sample[key].shape) == (3, expected_hw[0], expected_hw[1]), (
            f"Expected {key} shape (3, {expected_hw[0]}, {expected_hw[1]}), got {tuple(sample[key].shape)}"
        )
        video_shapes[key] = list(sample[key].shape)
    res["action_chunk_verified"] = list(sample["action"].shape)
    res["video_shapes"] = video_shapes
    _write_json(release_root / "checks/reader_verification.json", res)
    return res


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes-root", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--source-name", default="b601_real_98seg")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--video-width", type=int, default=0, help="Target MP4 width (0 for native source width, e.g. 1280)")
    p.add_argument("--video-height", type=int, default=0, help="Target MP4 height (0 for native source height, e.g. 720)")
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--preset", default="medium")
    p.add_argument("--episode-limit", type=int)
    p.add_argument("--allow-simulation", action="store_true")
    p.add_argument("--fast-image-check", action="store_true", help="Only decode first/last image headers during validation")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify-reader", action="store_true")
    p.add_argument("--report-json", type=Path)
    args = p.parse_args(argv)
    if not args.validate_only and args.output is None:
        p.error("--output is required unless --validate-only is set")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.source_name):
        p.error("--source-name must contain only [A-Za-z0-9_.-]")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    result = convert_to_release(args)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

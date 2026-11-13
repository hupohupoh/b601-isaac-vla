"""Create independent LeRobot v3 datasets without changing raw recordings."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from b601_vla.dataset30hz import (ceil_div, check_frame_sequence, feature_stats,
    grid_positions, motor_radians, previous_indices, rename_camera_keys,
    sample_values, video_filter, check_measured_angle_jumps)

SCALARS = ["timestamp", "frame_index", "episode_index", "index", "task_index"]
JOINTS = [f"joint_{i}.pos" for i in range(1, 7)] + ["gripper.pos"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_tables(paths):
    return pa.concat_tables([pq.read_table(p) for p in sorted(paths)], promote_options="default")


def probe(path):
    r = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of", "json", str(path)])
    return json.loads(r)["streams"][0]


def source_video_path(root, info, camera, chunk, file):
    return root / info["video_path"].format(video_key="observation.images." + camera,
        chunk_index=int(chunk), file_index=int(file))


def numeric_table(columns):
    fields = {}
    for name, values in columns.items():
        if name in ["action", "observation.state"]:
            fields[name] = pa.array(np.asarray(values, dtype=np.float32).tolist(), type=pa.list_(pa.float32()))
        elif name == "timestamp":
            fields[name] = pa.array(values, type=pa.float32())
        else:
            fields[name] = pa.array(values, type=pa.int64())
    return pa.table(fields)


def image_accumulator():
    return {"frames": 0, "pixels": 0, "sum": np.zeros(3), "sum2": np.zeros(3),
            "hist": np.zeros((3, 256), dtype=np.int64)}


def add_image(acc, image):
    x = image[::4, ::4].reshape(-1, 3)
    acc["frames"] += 1
    acc["pixels"] += len(x)
    acc["sum"] += x.sum(axis=0, dtype=np.float64)
    acc["sum2"] += np.square(x.astype(np.float64)).sum(axis=0)
    for c in range(3):
        acc["hist"][c] += np.bincount(x[:, c], minlength=256)


def finish_images(acc):
    if not acc["frames"]:
        raise ValueError("No image samples in episode")
    h = acc["hist"]
    mean = acc["sum"] / acc["pixels"] / 255
    std = np.sqrt(np.maximum(0, acc["sum2"] / acc["pixels"] / 255**2 - mean**2))
    shape = lambda x: np.asarray(x).reshape(3, 1, 1).tolist()
    return {"min": shape([np.flatnonzero(v)[0] / 255 for v in h]),
            "max": shape([np.flatnonzero(v)[-1] / 255 for v in h]),
            "mean": shape(mean), "std": shape(std), "count": [acc["frames"]],
            **{f"q{q:02d}": shape([np.searchsorted(np.cumsum(v), max(1, math.ceil(acc["pixels"] * q / 100))) / 255 for v in h])
               for q in [1, 10, 50, 90, 99]}}


def recompute_video_stats(output, episodes, videos):
    """Sample every 30th output frame, using RGB stride-4 pixel samples."""
    import av
    global_acc = {}
    per_episode = {}
    for key, v in videos.items():
        camera = v["camera"]
        acc = global_acc.setdefault(camera, image_accumulator())
        relevant = sorted([r for r in episodes if r[f"videos/{camera}/chunk_index"] == v["chunk"]
                           and r[f"videos/{camera}/file_index"] == v["file"]],
                          key=lambda r: r[f"videos/{camera}/from_timestamp"])
        intervals = [(round(r[f"videos/{camera}/from_timestamp"] * 30),
                      round(r[f"videos/{camera}/to_timestamp"] * 30), r["episode_index"]) for r in relevant]
        for _, _, ep in intervals:
            per_episode.setdefault((ep, camera), image_accumulator())
        j = 0
        with av.open(str(output / key)) as container:
            container.streams.video[0].thread_count = 2
            for i, frame in enumerate(container.decode(video=0)):
                while j < len(intervals) and i >= intervals[j][1]:
                    j += 1
                if j == len(intervals):
                    break
                start, end, ep = intervals[j]
                if i < start or (i - start) % 30:
                    continue
                rgb = frame.to_ndarray(format="rgb24")
                add_image(acc, rgb)
                add_image(per_episode[(ep, camera)], rgb)
        print("IMAGE_STATS", key, flush=True)
    for row in episodes:
        for camera in global_acc:
            for k, value in finish_images(per_episode[(row["episode_index"], camera)]).items():
                row[f"stats/{camera}/{k}"] = value
    return {camera: finish_images(acc) for camera, acc in global_acc.items()}


def convert(root, output, descriptor, profile):
    source = root / descriptor["folder"]
    final_output = output / descriptor["folder"]
    output = output / (descriptor["folder"] + ".incomplete")
    if output.exists() or final_output.exists():
        raise FileExistsError(f"Refusing to overwrite existing processed dataset: {output}")
    (output / "processing").mkdir(parents=True)
    info = read_json(source / "meta/info.json")
    old_stats = read_json(source / "meta/stats.json")
    original_eps = read_tables((source / "meta/episodes").rglob("*.parquet")).to_pylist()
    original_eps.sort(key=lambda r: r["episode_index"])
    raw = read_tables((source / "data").rglob("*.parquet")).to_pandas()
    if len(raw) != info["total_frames"] or len(original_eps) != info["total_episodes"]:
        raise ValueError("Source totals differ from metadata")
    fps = info["fps"]
    allow_video_gaps = profile.get("allow_video_gaps", False)
    if allow_video_gaps and fps not in (15, 30):
        raise ValueError("Video gap preservation requires an integer 30Hz resampling ratio")
    if fps not in [15, 25, 30]:
        raise ValueError("Unsupported source FPS")
    keep = ["action", "observation.state"] + SCALARS
    features = {k: copy.deepcopy(info["features"][k]) for k in keep}
    for name in ["action", "observation.state"]:
        features[name].update(shape=[7], names=JOINTS)
    for old, new in profile["cameras"].items():
        features["observation.images." + new] = copy.deepcopy(info["features"]["observation.images." + old])

    output_columns = {k: [] for k in keep}
    mapping = []
    episodes = []
    media = {}
    for oldrow in original_eps:
        ep = int(oldrow["episode_index"])
        group = raw[raw.episode_index == ep].sort_values("frame_index")
        check_frame_sequence(group.frame_index.to_numpy())
        n = len(group)
        start = int(oldrow["dataset_from_index"])
        if n != oldrow["length"] or oldrow["dataset_to_index"] != start + n:
            raise ValueError(f"Episode {ep} length mismatch")
        if not np.array_equal(group["index"].to_numpy(), np.arange(start, start + n)):
            raise ValueError("Source global index mismatch")
        if not np.allclose(group.timestamp, np.arange(n) / fps, atol=1e-5, rtol=0):
            raise ValueError("Source timestamps are not on the declared grid")
        positions, first_grid = grid_positions(start, n, fps)
        previous = previous_indices(positions, n)
        following = np.minimum(previous + 1, n - 1)
        alpha = np.clip(positions - previous, 0, 1)
        states = motor_radians(np.stack(group["observation.state"])[:, profile["state_indices"]], profile["unit"])
        actions = motor_radians(np.stack(group.action), profile["unit"])
        check_measured_angle_jumps(states, fps,
            allow_native_jumps=profile.get("allow_measured_jump_without_resampling", False))
        count = len(positions)
        offset = len(output_columns["index"])
        cols = {"action": sample_values(actions, positions, linear=False).astype(np.float32),
                "observation.state": sample_values(states, positions, linear=True).astype(np.float32),
                "timestamp": (np.arange(count) / 30).astype(np.float32),
                "frame_index": np.arange(count), "episode_index": np.full(count, ep),
                "index": np.arange(offset, offset + count),
                "task_index": group.task_index.to_numpy()[previous]}
        for k, v in cols.items():
            output_columns[k].extend(v.tolist())
        row = {k: copy.deepcopy(v) for k, v in oldrow.items() if not k.startswith(("stats/", "videos/"))}
        row.update(length=count, dataset_from_index=offset, dataset_to_index=offset + count)
        row.update({"data/chunk_index": 0, "data/file_index": 0,
                    "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0})
        for k, values in cols.items():
            stats = feature_stats(values if np.asarray(values).ndim > 1 else np.asarray(values)[:, None])
            row.update({f"stats/{k}/{s}": value for s, value in stats.items()})
        for old, new in profile["cameras"].items():
            oldcam = "observation.images." + old
            camera = "observation.images." + new
            chunk, file = (int(oldrow[f"videos/{oldcam}/{x}"]) for x in ["chunk_index", "file_index"])
            from_frame = round(oldrow[f"videos/{oldcam}/from_timestamp"] * fps)
            to_frame = round(oldrow[f"videos/{oldcam}/to_timestamp"] * fps)
            if to_frame - from_frame != n:
                raise ValueError(f"Video/data source lengths differ: {ep} {oldcam}")
            global_start = start - from_frame
            if allow_video_gaps:
                global_start = 0
            global_file_first = ceil_div(global_start * 30, fps)
            key = f"videos/{camera}/chunk-{chunk:03d}/file-{file:03d}.mp4"
            video = media.setdefault(key, {"camera": camera, "chunk": chunk, "file": file,
                "source_path": str(source_video_path(source, info, old, chunk, file)),
                "source_global_start": global_start, "source_frames": 0})
            if video["source_global_start"] != global_start:
                raise ValueError("Source video shard has inconsistent global frame origin")
            video["source_frames"] = max(video["source_frames"], to_frame)
            row.update({f"videos/{camera}/chunk_index": chunk, f"videos/{camera}/file_index": file,
                f"videos/{camera}/from_timestamp": (ceil_div(from_frame * 30, fps) if allow_video_gaps else first_grid - global_file_first) / 30,
                f"videos/{camera}/to_timestamp": ((ceil_div(from_frame * 30, fps) if allow_video_gaps else first_grid - global_file_first) + count) / 30})
            if fps == 30:
                for k, value in oldrow.items():
                    if k.startswith(f"stats/{oldcam}/"):
                        row[k.replace(oldcam, camera)] = copy.deepcopy(value)
        episodes.append(row)
        for i in range(count):
            mapping.append({"index": offset + i, "episode_index": ep,
                "source_frame_left": int(previous[i]), "source_frame_right": int(following[i]),
                "source_state_alpha": float(alpha[i]),
                "source_time_in_episode": float(positions[i] / fps),
                "source_action_index": int(group["index"].iloc[previous[i]])})
    for key, video in media.items():
        dest = output / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        srcprobe = probe(video["source_path"])
        actual_source_frames = int(srcprobe["nb_frames"])
        if (actual_source_frames < video["source_frames"] if allow_video_gaps
                else actual_source_frames != video["source_frames"]):
            raise ValueError(f"Source shard frame count does not match episodes: {key}")
        video["source_frames"] = actual_source_frames
        first = ceil_div(video["source_global_start"] * 30, fps)
        expected = ceil_div((video["source_global_start"] + video["source_frames"]) * 30, fps) - first
        if fps == 30:
            shutil.copy2(video["source_path"], dest)
        else:
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "2",
                "-i", video["source_path"], "-filter_threads", "1", "-vf", video_filter(video["source_global_start"], fps),
                "-fps_mode", "passthrough", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", "-y", str(dest)]
            subprocess.run(command, check=True, timeout=1800)
        result = probe(dest)
        if int(result["nb_frames"]) != expected or result["r_frame_rate"] != "30/1":
            raise ValueError(f"Output frame mismatch {key}: expected {expected}, got {result}")
        video.update(output_probe=result, output_frames=expected)
        print("VIDEO", descriptor["number"], key, expected, flush=True)

    stats = {k: feature_stats(np.asarray(v) if k in ["action", "observation.state"] else np.asarray(v)[:, None])
             for k, v in output_columns.items()}
    if fps == 30:
        for old, new in profile["cameras"].items():
            stats["observation.images." + new] = copy.deepcopy(old_stats["observation.images." + old])
    else:
        stats.update(recompute_video_stats(output, episodes, media))
    for old, new in profile["cameras"].items():
        f = features["observation.images." + new]
        example = next(v["output_probe"] for v in media.values() if v["camera"] == "observation.images." + new)
        f["info"] = {"video.height": example["height"], "video.width": example["width"],
            "video.codec": example["codec_name"], "video.pix_fmt": "yuv420p", "video.fps": 30,
            "video.channels": 3, "video.is_depth_map": False, "has_audio": False}
    info.update(fps=30, total_frames=len(output_columns["index"]), features=features,
        data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    for name, table in [("data/chunk-000/file-000.parquet", numeric_table(output_columns)),
                        ("meta/episodes/chunk-000/file-000.parquet", pa.Table.from_pylist(episodes)),
                        ("processing/frame_mapping.parquet", pa.Table.from_pylist(mapping))]:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
    shutil.copy2(source / "meta/tasks.parquet", output / "meta/tasks.parquet")
    shutil.copy2(source / "meta/info.json", output / "processing/source_info.json")
    for original_path in (source / "data").rglob("*.parquet"):
        auxiliary_path = output / "processing/original_numeric" / original_path.relative_to(source)
        auxiliary_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original_path, auxiliary_path)
    source_robot_config = info.pop("robot_config", None)
    if source_robot_config is not None:
        write_json(output / "processing/source_robot_config.json", source_robot_config)
    write_json(output / "meta/info.json", info)
    write_json(output / "meta/stats.json", stats)
    write_json(output / "processing/video_manifest.json", media)
    write_json(output / "processing/source_contract.json", {
        "source_repo_id": descriptor["repo_id"], "source_sha": descriptor["sha"],
        "raw_root": str(source), "profile": profile,
        "source_joint_names": read_json(source / "meta/info.json")["features"]["action"]["names"],
        "output_angle_unit": "radians", "gripper_representation": "native_motor_angle",
        "target_dm_mapping_verified": False, "cross_source_zero_and_sign_alignment_verified": False,
        "action_sampling": "causal zero-order hold of executed targets",
        "measured_state_sampling": "linear continuous motor angle, last state held at episode tail; no wrapping",
        "video_sampling": "causal previous-frame hold on source-global 30 Hz grid",
        "episode_time_policy": "reset timestamps to zero; original global-grid phase recorded in frame mapping",
        "image_stats": "original sampled stats for identical 30Hz video copies; re-estimated per episode every 30th output frame (RGB stride 4) for resampled videos",
        "source_auxiliary_fields": [k for k in raw.columns if k not in keep],
        "source_extra_state_fields": read_json(source / "meta/info.json")["features"]["observation.state"]["names"][7:],
        "normalization": "No dataset values normalized. Statistics cover this full source; recompute train-only statistics after user selects data/splits.",
        "processing_completed_unix": time.time()})
    output.rename(final_output)
    return {"number": descriptor["number"], "output": str(final_output), "episodes": len(episodes),
            "frames": len(output_columns["index"]), "videos": len(media), "source_fps": fps,
            "output_fps": 30, "angle_unit": "radians", "tasks_changed": False,
            "target_dm_mapping_verified": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=PROJECT / "configs/datasets_30hz.json")
    parser.add_argument("--numbers", type=int, nargs="*")
    args = parser.parse_args()
    manifest = read_json(args.raw_root / "download_manifest.json")
    config = read_json(args.profiles)
    args.output.mkdir(parents=True, exist_ok=True)
    results_path = args.output / "processing_results.json"
    results = read_json(results_path) if results_path.exists() else []
    for profile in config["profiles"]:
        if args.numbers and profile["number"] not in args.numbers:
            continue
        if not profile["enabled"]:
            result = {"number": profile["number"], "status": "skipped", "reason": profile["reason"]}
        else:
            descriptor = next(d for d in manifest if d["number"] == profile["number"])
            result = {"status": "processed", **convert(args.raw_root, args.output, descriptor, profile)}
        results = sorted([r for r in results if r["number"] != profile["number"]] + [result], key=lambda r: r["number"])
        write_json(args.output / "processing_results.json", results)
    shutil.copy2(args.profiles, args.output / "profiles_used.json")
    print("DONE", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()

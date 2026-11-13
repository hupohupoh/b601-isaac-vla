"""Read every episode boundary with the official loader and verify all numeric rows."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from b601_vla.dataset30hz import ceil_div, check_frame_sequence, feature_stats, motor_radians, map_gripper, map_arm_actions
from process_datasets_30hz import read_tables, read_json, write_json, probe


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(root):
    contract = read_json(root / "processing/source_contract.json")
    source = Path(contract["raw_root"])
    profile = contract["profile"]
    info = read_json(root / "meta/info.json")
    raw_info = read_json(source / "meta/info.json")
    data = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pandas()
    original = read_tables((source / "data").rglob("*.parquet")).to_pandas().sort_values("index")
    episodes = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    old_episodes = {r["episode_index"]: r for r in read_tables((source / "meta/episodes").rglob("*.parquet")).to_pylist()}
    mapping = pq.read_table(root / "processing/frame_mapping.parquet").to_pandas()
    assert info["fps"] == 30
    assert len(data) == info["total_frames"] == len(mapping)
    assert len(episodes) == info["total_episodes"] == raw_info["total_episodes"]
    assert len(data) == ceil_div(len(original) * 30, raw_info["fps"])
    assert np.array_equal(data["index"], np.arange(len(data)))
    assert sha256(source / "meta/tasks.parquet") == sha256(root / "meta/tasks.parquet")
    assert sha256(source / "meta/info.json") == sha256(root / "processing/source_info.json")
    auxiliary_files = 0
    for f in (source / "data").rglob("*.parquet"):
        assert sha256(f) == sha256(root / "processing/original_numeric" / f.relative_to(source))
        auxiliary_files += 1
    assert not contract["target_dm_mapping_verified"]
    epbase = {k: v["dataset_from_index"] for k, v in old_episodes.items()}
    bases = mapping.episode_index.map(epbase).to_numpy(dtype=np.int64)
    left = bases + mapping.source_frame_left.to_numpy()
    right = bases + mapping.source_frame_right.to_numpy()
    alpha = mapping.source_state_alpha.to_numpy()[:, None]
    source_states = motor_radians(np.stack(original["observation.state"])[:, profile["state_indices"]], profile["unit"])
    source_actions = motor_radians(np.stack(original.action), profile["unit"])
    expected_state = source_states[left] * (1 - alpha) + source_states[right] * alpha
    expected_action = source_actions[mapping.source_action_index]
    gripper_map = contract.get("gripper_mapping")
    if gripper_map:
        expected_state, expected_action = map_gripper(expected_state, expected_action, action_scale=gripper_map["action_scale"])
    arm_map = contract.get("arm_action_mapping")
    if arm_map:
        expected_action = map_arm_actions(expected_action, arm_map["reversed_axes_one_based"])
    actual_state = np.stack(data["observation.state"])
    actual_action = np.stack(data.action)
    np.testing.assert_allclose(actual_state, expected_state, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(actual_action, expected_action, atol=1e-6, rtol=1e-6)
    if gripper_map:
        assert np.all(actual_state[:, -1] <= 0) and np.all(actual_action[:, -1] <= 0)
    assert np.isfinite(actual_state).all() and np.isfinite(actual_action).all()
    stats = read_json(root / "meta/stats.json")
    for key, values in [("action", actual_action), ("observation.state", actual_state)]:
        expected = feature_stats(values)
        for stat, value in expected.items():
            np.testing.assert_allclose(stats[key][stat], value, rtol=1e-6, atol=1e-7)
    offset = 0
    for row in episodes:
        first, last = row["dataset_from_index"], row["dataset_to_index"]
        assert first == offset and last - first == row["length"]
        offset = last
        check_frame_sequence(data.iloc[first:last].frame_index.to_numpy())
        np.testing.assert_allclose(data.iloc[first:last].timestamp, np.arange(last - first) / 30, atol=1e-5, rtol=0)
        assert row["tasks"] == old_episodes[row["episode_index"]]["tasks"]
        assert len(set(data.iloc[first:last].episode_index)) == 1
    video_manifest = read_json(root / "processing/video_manifest.json")
    copied_videos_checked = 0
    for path, entry in video_manifest.items():
        current = probe(root / path)
        assert current["r_frame_rate"] == "30/1"
        assert int(current["nb_frames"]) == entry["output_frames"]
        if raw_info["fps"] == 30:
            assert sha256(root / path) == sha256(entry["source_path"])
            copied_videos_checked += 1
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(root.parent.parent / "processing_cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(root.parent.parent / "processing_cache/datasets")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/source" + str(profile["number"]) + "_30hz", root=root, video_backend="pyav",
                        delta_timestamps={"action": [i / 30 for i in range(50)]})
    calls = 0
    for row in episodes:
        for index in [row["dataset_from_index"], row["dataset_to_index"] - 1]:
            sample = ds[index]
            assert tuple(sample["action"].shape) == (50, 7)
            assert tuple(sample["observation.state"].shape) == (7,)
            indices = np.minimum(np.arange(index, index + 50), row["dataset_to_index"] - 1)
            np.testing.assert_allclose(sample["action"].numpy(), actual_action[indices], atol=1e-6)
            for old, new in profile["cameras"].items():
                key = "observation.images." + new
                frame = sample[key].numpy()
                assert frame.shape == (3, *info["features"][key]["shape"][:2])
                assert np.isfinite(frame).all() and frame.min() >= 0 and frame.max() <= 1
            calls += 1
        if calls % 20 == 0:
            print("LOADER_BOUNDARIES", profile["number"], calls, flush=True)
    return {"number": profile["number"], "validated": True, "episodes": len(episodes),
        "frames": len(data), "video_files": len(video_manifest), "loader_boundary_reads": calls,
        "loader_action_chunk": [50, 7], "task_file_sha256": sha256(root / "meta/tasks.parquet"),
        "copied_video_hashes_checked": copied_videos_checked,
        "source_numeric_auxiliary_files_checked": auxiliary_files,
        "state_max_abs_roundtrip_error_rad": float(np.max(np.abs(actual_state - expected_state))),
        "gripper_range_rad": [float(actual_action[:, -1].min()), float(actual_action[:, -1].max())],
        "lerobot_version": importlib.metadata.version("lerobot"),
        "reversed_arm_action_axes": arm_map["reversed_axes_one_based"] if arm_map else [],
        "target_dm_mapping_verified": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--numbers", type=int, nargs="*")
    args = parser.parse_args()
    summary_path = args.output / "validation_results.json"
    results = read_json(summary_path) if summary_path.exists() else []
    for entry in read_json(args.output / "processing_results.json"):
        if entry["status"] != "processed" or (args.numbers and entry["number"] not in args.numbers):
            continue
        result = validate(Path(entry["output"]))
        results = sorted([r for r in results if r["number"] != result["number"]] + [result], key=lambda r: r["number"])
        write_json(summary_path, results)
        print("VALIDATED", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

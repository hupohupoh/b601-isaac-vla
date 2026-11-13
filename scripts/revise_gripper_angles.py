"""Create a new immutable revision with the user's gripper sign/scale convention."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from b601_vla.dataset30hz import feature_stats, map_gripper
from process_datasets_30hz import convert, read_json, write_json


def revise(base, output_root, descriptor, profile, *, owned_stage=False):
    base = Path(base)
    contract = read_json(base / "processing/source_contract.json")
    if contract.get("gripper_mapping"):
        raise ValueError("Input already has a gripper mapping; never multiply six twice")
    final = output_root / descriptor["folder"]
    stage = output_root / (descriptor["folder"] + ".incomplete")
    if stage.exists() or final.exists():
        raise FileExistsError("Refusing to overwrite a gripper revision")
    if owned_stage:
        expected_parent = (output_root / "_source_stage").resolve()
        if base.resolve().parent != expected_parent or stage.resolve().parent != output_root.resolve():
            raise ValueError("Stage move is outside the explicitly owned output workspace")
        base.rename(stage)
    else:
        shutil.copytree(base, stage)
    path = stage / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    original_states = np.stack(table["observation.state"].to_pylist())
    original_actions = np.stack(table["action"].to_pylist())
    scale = profile["gripper_action_scale"]
    states, actions = map_gripper(original_states, original_actions, action_scale=scale)
    states, actions = states.astype(np.float32), actions.astype(np.float32)
    assert np.array_equal(states[:, :6], original_states[:, :6])
    assert np.array_equal(actions[:, :6], original_actions[:, :6])
    for key, values in [("observation.state", states), ("action", actions)]:
        table = table.set_column(table.schema.get_field_index(key), table.schema.field(key),
            pa.array(values.tolist(), type=pa.list_(pa.float32())))
    pq.write_table(table, path)
    ep_path = stage / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pq.read_table(ep_path).to_pylist()
    for row in episodes:
        first, end = row["dataset_from_index"], row["dataset_to_index"]
        for key, values in [("observation.state", states[first:end]), ("action", actions[first:end])]:
            for stat, value in feature_stats(values).items():
                row[f"stats/{key}/{stat}"] = value
    pq.write_table(pa.Table.from_pylist(episodes), ep_path)
    stats_path = stage / "meta/stats.json"
    stats = read_json(stats_path)
    stats["observation.state"], stats["action"] = feature_stats(states), feature_stats(actions)
    write_json(stats_path, stats)
    contract["profile"] = copy.deepcopy(profile)
    contract["gripper_mapping"] = {"version": 2, "state_formula": "-abs(state_gripper)",
        "action_formula": f"-abs(action_gripper)*{scale}", "action_scale": scale,
        "stage": "after temporal resampling and angle-unit conversion",
        "native_limit_clipping_applied": False, "arm_columns_changed": False,
        "user_approved": True, "output_angle_unit": "radians"}
    contract["gripper_representation"] = "negative_motor_angle_or_requested_target_before_native_limits"
    contract["source_action_coordinate_note"] = ("First six recorded control coordinates retained. Only gripper input mapped; no whole-arm direction/zero conversion."
        if descriptor["number"] in [4, 9] else "Original arm coordinates retained.")
    contract["revision_input"] = "raw export" if owned_stage else str(base)
    write_json(stage / "processing/source_contract.json", contract)
    stage.rename(final)
    return {"number": descriptor["number"], "status": "processed", "output": str(final),
        "episodes": len(episodes), "frames": len(states), "output_fps": 30,
        "gripper_action_scale": scale, "native_limit_clipping_applied": False,
        "state_gripper_range_deg": np.rad2deg([states[:, -1].min(), states[:, -1].max()]).tolist(),
        "action_gripper_range_deg": np.rad2deg([actions[:, -1].min(), actions[:, -1].max()]).tolist(),
        "arm_columns_unchanged": True, "target_dm_mapping_verified": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=PROJECT / "configs/datasets_gripper_negative_v2.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(args.raw_root / "download_manifest.json")
    config = read_json(args.profiles)
    results = []
    for profile in config["profiles"]:
        descriptor = next(d for d in manifest if d["number"] == profile["number"])
        if not profile["enabled"]:
            result = {"number": profile["number"], "status": "skipped", "reason": profile["reason"]}
        else:
            base = args.baseline / descriptor["folder"]
            owned = not base.exists()
            if owned:
                stage_root = args.output / "_source_stage"
                stage_root.mkdir(exist_ok=True)
                built = convert(args.raw_root, stage_root, descriptor, profile)
                base = Path(built["output"])
            result = revise(base, args.output, descriptor, profile, owned_stage=owned)
        results.append(result)
        write_json(args.output / "processing_results.json", sorted(results, key=lambda r: r["number"]))
        print("REVISION", result, flush=True)
    shutil.copy2(args.profiles, args.output / "profiles_used.json")


if __name__ == "__main__":
    main()

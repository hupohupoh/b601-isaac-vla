"""Copy v2 into a new revision and fix approved source-internal action directions."""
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
from b601_vla.dataset30hz import feature_stats, map_arm_actions
from process_datasets_30hz import read_json, write_json

REVERSED_AXES = {4: [3, 4, 5], 9: [1, 2, 6]}
SOURCE_COMMIT = "0da1a1a5575905d77823227003ffee7672059780"


def revise(base, output_root, entry, profile):
    contract = read_json(base / "processing/source_contract.json")
    if contract.get("arm_action_mapping"):
        raise ValueError("Input already contains an arm action mapping")
    if not contract.get("gripper_mapping"):
        raise ValueError("Expected the approved v2 gripper revision")
    final = output_root / base.name
    stage = output_root / (base.name + ".incomplete")
    if stage.exists() or final.exists():
        raise FileExistsError("Refusing to overwrite a revision")
    shutil.copytree(base, stage)
    axes = REVERSED_AXES.get(entry["number"], [])
    if profile["reversed_arm_action_axes"] != axes:
        raise ValueError("Profile does not match the explicitly approved axes")
    path = stage / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    before = np.stack(table["action"].to_pylist()).astype(np.float32)
    actions = map_arm_actions(before, axes).astype(np.float32)
    if axes:
        table = table.set_column(table.schema.get_field_index("action"), table.schema.field("action"),
            pa.array(actions.tolist(), type=pa.list_(pa.float32())))
        pq.write_table(table, path)
        ep_path = stage / "meta/episodes/chunk-000/file-000.parquet"
        episodes = pq.read_table(ep_path).to_pylist()
        for row in episodes:
            values = actions[row["dataset_from_index"]:row["dataset_to_index"]]
            for stat, value in feature_stats(values).items():
                row[f"stats/action/{stat}"] = value
        pq.write_table(pa.Table.from_pylist(episodes), ep_path)
        stats_path = stage / "meta/stats.json"
        stats = read_json(stats_path)
        stats["action"] = feature_stats(actions)
        write_json(stats_path, stats)
    contract["profile"] = copy.deepcopy(profile)
    contract["arm_action_mapping"] = {"version": 3, "reversed_axes_one_based": axes,
        "formula": "action[j] *= -1 for the listed axes only", "state_changed": False,
        "gripper_changed": False, "user_approved": True,
        "source_driver_reference_commit": SOURCE_COMMIT,
        "purpose": "source-internal action-to-feedback motor direction correction",
        "cross_source_physical_calibration_verified": False}
    contract["source_action_coordinate_note"] = (
        "Specified arm action signs corrected against source feedback. "
        "No cross-source physical axis or zero-pose calibration is asserted.")
    contract["revision_input"] = str(base)
    write_json(stage / "processing/source_contract.json", contract)
    stage.rename(final)
    result = copy.deepcopy(entry)
    result.update(output=str(final), reversed_arm_action_axes=axes,
        arm_columns_unchanged=not bool(axes), state_unchanged_from_v2=True,
        gripper_unchanged_from_v2=True, target_dm_mapping_verified=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profiles", type=Path, default=PROJECT / "configs/datasets_action_directions_v3.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    config = read_json(args.profiles)
    profiles = {p["number"]: p for p in config["profiles"]}
    results = []
    for entry in read_json(args.baseline / "processing_results.json"):
        result = (revise(Path(entry["output"]), args.output, entry, profiles[entry["number"]])
                  if entry["status"] == "processed" else copy.deepcopy(entry))
        results.append(result)
        write_json(args.output / "processing_results.json", results)
        print("REVISION", result, flush=True)
    shutil.copy2(args.profiles, args.output / "profiles_used.json")


if __name__ == "__main__":
    main()

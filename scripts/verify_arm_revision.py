"""Verify exact v2/v3 preservation outside the explicitly approved action axes."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from process_datasets_30hz import read_json, write_json
from revise_arm_directions import REVERSED_AXES
from validate_datasets_30hz import sha256
from b601_vla.dataset30hz import feature_stats


def verify(baseline, output):
    results = []
    for entry in read_json(output / "processing_results.json"):
        if entry["status"] != "processed":
            continue
        current = Path(entry["output"])
        prior = baseline / current.name
        axes = REVERSED_AXES.get(entry["number"], [])
        changed = {"processing/source_contract.json"}
        if axes:
            changed.update({"data/chunk-000/file-000.parquet", "meta/stats.json",
                            "meta/episodes/chunk-000/file-000.parquet"})
        old_files = {p.relative_to(prior).as_posix() for p in prior.rglob("*") if p.is_file()}
        new_files = {p.relative_to(current).as_posix() for p in current.rglob("*") if p.is_file()}
        assert old_files == new_files
        checked = 0
        for relative in sorted(old_files - changed):
            assert sha256(prior / relative) == sha256(current / relative), relative
            checked += 1
        a = pq.read_table(prior / "data/chunk-000/file-000.parquet")
        b = pq.read_table(current / "data/chunk-000/file-000.parquet")
        assert a.drop(["action"]).equals(b.drop(["action"]))
        before = np.stack(a["action"].to_pylist()).astype(np.float32)
        after = np.stack(b["action"].to_pylist()).astype(np.float32)
        expected = before.copy()
        expected[:, [j - 1 for j in axes]] *= -1
        assert np.array_equal(after.view(np.uint32), expected.view(np.uint32))
        ep_relative = "meta/episodes/chunk-000/file-000.parquet"
        ea, eb = pq.read_table(prior / ep_relative), pq.read_table(current / ep_relative)
        action_columns = [k for k in ea.column_names if k.startswith("stats/action/")]
        assert ea.drop(action_columns).equals(eb.drop(action_columns))
        for row in eb.to_pylist():
            for stat, values in feature_stats(after[row["dataset_from_index"]:row["dataset_to_index"]]).items():
                np.testing.assert_allclose(row[f"stats/action/{stat}"], values, rtol=1e-6, atol=1e-7)
        sa, sb = read_json(prior / "meta/stats.json"), read_json(current / "meta/stats.json")
        sa.pop("action")
        sb.pop("action")
        assert sa == sb
        results.append({"number": entry["number"], "frames": len(after), "verified": True,
            "reversed_axes": axes, "unchanged_file_hashes": checked,
            "non_action_columns_identical": True, "all_action_bits_match_expected": True,
            "gripper_bits_identical": True, "episode_action_statistics_checked": len(eb),
            "non_action_statistics_identical": True})
        print("PRESERVED", results[-1], flush=True)
    write_json(output / "v2_comparison.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.baseline, args.output)

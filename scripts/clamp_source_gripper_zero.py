"""Copy raw negative-gripper sources 1/6/8 and clamp only positive J7 to zero.

Keep source units/FPS and all other values. This is not the 30 Hz training export.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from process_datasets_30hz import read_json, write_json
from validate_datasets_30hz import sha256
from b601_vla.dataset30hz import feature_stats

KEYS = ("observation.state", "action")


def update_gripper_stats(stats, values):
    """Update only J7 statistics; retain all original six-axis statistics."""
    result = copy.deepcopy(stats)
    computed = feature_stats(np.asarray(values)[:, None])
    for key in result:
        if key != "count":
            result[key][-1] = computed[key][0]
    return result


def process(raw_root, output):
    if output.exists():
        raise FileExistsError("Use an empty new output directory")
    output.mkdir(parents=True)
    results = []
    for descriptor in read_json(raw_root / "download_manifest.json"):
        if descriptor["number"] not in (1, 6, 8):
            continue
        source = raw_root / descriptor["folder"]
        final = output / source.name
        stage = output / (source.name + ".incomplete")
        hashes = {f.relative_to(source).as_posix(): sha256(f)
                  for f in source.rglob("*") if f.is_file()}
        shutil.copytree(source, stage)
        changed_files = set()
        positive_counts = dict.fromkeys(KEYS, 0)
        frames = []
        changed_keys = set()
        for path in sorted((stage / "data").rglob("*.parquet")):
            table = pq.read_table(path)
            original = table
            for key in KEYS:
                values = np.asarray(table[key].to_pylist(), dtype=np.float32)
                if values.ndim != 2 or values.shape[1] != 7 or not np.isfinite(values).all():
                    raise ValueError("Expected finite seven-position fields")
                positive = values[:, -1] > 0
                positive_counts[key] += int(positive.sum())
                if positive.any():
                    values[positive, -1] = 0
                    changed_keys.add(key)
                    table = table.set_column(table.schema.get_field_index(key), table.schema.field(key),
                        pa.array(values.tolist(), type=table.schema.field(key).type))
            if not table.equals(original):
                pq.write_table(table, path)
                changed_files.add(path.relative_to(stage).as_posix())
            # Check the on-disk result, not merely an in-memory candidate.
            actual = pq.read_table(path)
            assert original.drop(list(KEYS)).equals(actual.drop(list(KEYS)))
            for key in KEYS:
                before = np.asarray(original[key].to_pylist(), dtype=np.float32)
                after = np.asarray(actual[key].to_pylist(), dtype=np.float32)
                expected = before.copy()
                expected[expected[:, -1] > 0, -1] = 0
                assert np.array_equal(after.view(np.uint32), expected.view(np.uint32))
            frames.append(actual.to_pandas())
        import pandas as pd
        data = pd.concat(frames).sort_values("index")
        values = {key: np.stack(data[key])[:, -1] for key in changed_keys}
        if changed_keys:
            stats = read_json(stage / "meta/stats.json")
            for key in changed_keys:
                stats[key] = update_gripper_stats(stats[key], values[key])
            write_json(stage / "meta/stats.json", stats)
            changed_files.add("meta/stats.json")
            for path in (stage / "meta/episodes").rglob("*.parquet"):
                rows = pq.read_table(path).to_pylist()
                for row in rows:
                    episode = data[data.episode_index == row["episode_index"]]
                    for key in changed_keys:
                        old = {name.removeprefix(f"stats/{key}/"): value for name, value in row.items()
                               if name.startswith(f"stats/{key}/")}
                        updated = update_gripper_stats(old, np.stack(episode[key])[:, -1])
                        for stat, value in updated.items():
                            row[f"stats/{key}/{stat}"] = value
                pq.write_table(pa.Table.from_pylist(rows), path)
                changed_files.add(path.relative_to(stage).as_posix())
        # Everything outside numeric/stats files must be byte-identical, including videos.
        for relative, digest in hashes.items():
            assert sha256(source / relative) == digest, "Original file modified"
            if relative not in changed_files:
                assert sha256(stage / relative) == digest, relative
        info = read_json(stage / "meta/info.json")
        result = {"number": descriptor["number"], "source": str(source), "output": str(final),
            "source_sha": descriptor["sha"], "formula": "J7 = min(J7, 0)",
            "positive_values_set_to_zero": positive_counts, "frames": len(data),
            "fps_retained": info["fps"], "angle_unit_conversion": False,
            "scale_six_applied": False, "lower_limit_clipping": False,
            "all_other_numeric_values_bitwise_preserved": True,
            "original_file_hashes_verified": len(hashes), "unchanged_output_file_hashes_verified": len(hashes)-len(changed_files),
            "training_export_completed": False,
            "source_unit_and_physical_reference_confirmation": "Not established by this clipping operation"}
        write_json(stage / "processing/gripper_upper_zero.json", result)
        stage.rename(final)
        results.append(result)
        write_json(output / "processing_results.json", results)
        print("CLAMPED", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    process(args.raw_root, args.output)

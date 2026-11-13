"""Data meaning and synchronization tests for the minimal native GUI."""
from pathlib import Path
import importlib.util
import json
import math
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

DEPS = bool(importlib.util.find_spec("pyarrow"))
if DEPS:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from b601_vla import gripper_viewer as api


@unittest.skipUnless(DEPS, "Viewer data dependencies required")
class GripperViewerTests(unittest.TestCase):
    def setUp(self):
        cache = Path(__file__).resolve().parents[1] / "cache/viewer_tests"
        cache.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self):
        root = self.root / "raw"
        (root / "meta/episodes/chunk-000").mkdir(parents=True)
        (root / "data/chunk-000").mkdir(parents=True)
        info = {"fps": 25,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {"observation.state": {"names": [f"q{i}.pos" for i in range(7)] + [f"q{i}.torq" for i in range(7)] + [f"q{i}.vel" for i in range(7)]}, "observation.images.main": {"dtype": "video", "shape": [8, 8, 3]}, "observation.images.wrist": {"dtype": "video", "shape": [8, 8, 3]}}}
        (root / "meta/info.json").write_text(json.dumps(info))
        pq.write_table(pa.Table.from_pylist([{"episode_index": 9, "length": 2,
            "data/chunk_index": 0, "data/file_index": 0,
            "videos/observation.images.main/chunk_index": 0,
            "videos/observation.images.main/file_index": 2,
            "videos/observation.images.main/from_timestamp": 4.0,
            "videos/observation.images.wrist/chunk_index": 0,
            "videos/observation.images.wrist/file_index": 1,
            "videos/observation.images.wrist/from_timestamp": 10.3}]), root / "meta/episodes/chunk-000/file-000.parquet")
        rows = [{"episode_index": 9, "frame_index": i, "timestamp": i / 25,
                 "observation.state": [float(i + j) for j in range(21)],
                 "action": [-float(i + j) for j in range(7)]} for i in [1, 0]]
        pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
        return root

    def test_raw_episode_selection_is_metadata_based_and_frame_sorted(self):
        ds = api.ReviewDataset(self.fixture(), number=7, unit="degrees")
        self.assertEqual(ds.episode_ids, [9])
        ep = ds.load_episode(9)
        self.assertEqual(ep.length, 2)
        self.assertEqual(ep.sample(1)["state"], list(map(float, range(1, 8))))
        self.assertEqual(ep.sample(1)["action"], list(map(float, range(-1, -8, -1))))
        path, timestamp = ep.video_position("main", 1)
        self.assertEqual(path.name, "file-002.mp4")
        self.assertAlmostEqual(timestamp, 4.04)

    def test_known_radians_are_degrees_without_wrapping(self):
        values, suffix = api.display_angles([math.pi, -1.5 * math.pi, math.radians(310.12)], "radians")
        np.testing.assert_allclose(values, [180, -270, 310.12])
        self.assertEqual(suffix, "°")

    def test_two_cameras_share_data_frame_but_resolve_their_own_offsets(self):
        ep = api.ReviewDataset(self.fixture(), number=7, unit="degrees").load_episode(9)
        positions = ep.video_positions(["main", "wrist"], 1)
        self.assertAlmostEqual(positions["main"][1], 4.04)
        self.assertAlmostEqual(positions["wrist"][1], 10.34)
        self.assertEqual(positions["wrist"][0].name, "file-001.mp4")

    def test_unknown_unit_does_not_get_guessed(self):
        values, suffix = api.display_angles([-270, 310.12], None)
        np.testing.assert_allclose(values, [-270, 310.12])
        self.assertEqual(suffix, "")

    def test_endpoint_record_retains_state_action_and_native_unit(self):
        ep = api.ReviewDataset(self.fixture(), number=7, unit="degrees").load_episode(9)
        record = ep.observation("open", "main", 1)
        target = self.root / "definitions.jsonl"
        api.append_observation(target, record)
        api.append_observation(target, ep.observation("closed", "main", 0))
        rows = [json.loads(s) for s in target.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["state_gripper_raw"], 7)
        self.assertEqual(rows[0]["action_gripper_raw"], -7)
        self.assertEqual(rows[0]["unit"], "degrees")
        self.assertEqual(rows[0]["episode_index"], 9)
        self.assertEqual(rows[0]["frame_index"], 1)
        self.assertEqual(rows[0]["label"], "open")


if __name__ == "__main__":
    unittest.main()

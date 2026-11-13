"""CPU tests for the standalone release helper; no training or GPU calls."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
os.environ["HF_HOME"] = "D:/B601_full_datasets_20261113/processing_cache/huggingface"
os.environ["HF_DATASETS_CACHE"] = "D:/B601_full_datasets_20261113/processing_cache/datasets"
ASSETS = Path(__file__).resolve().parents[1] / "portable_release_assets"
TRAINING = ASSETS / "training"
sys.path.insert(0, str(TRAINING))


def import_helper(name):
    path = TRAINING / f"{name}.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"portable_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TASKS = [
    {"task_id": 1, "task_index": 0, "task": "Author sentence A", "source_id": 1},
    {"task_id": 2, "task_index": 1, "task": "Author sentence B", "source_id": 2},
    {"task_id": 3, "task_index": 2, "task": "Author sentence C", "source_id": 2},
]


class ReleaseSamplerTests(unittest.TestCase):
    def setUp(self):
        self.api = import_helper("release_dataset")
        self.assertIsNotNone(self.api, "Standalone release_dataset.py has not been implemented")

    def test_hierarchical_probability_mass_ignores_source_frame_imbalance(self):
        indices = [0] * 100 + [1] * 3 + [2] * 9
        sampler = self.api.build_sampler(indices, TASKS)
        weights = sampler.weights.tolist()
        self.assertAlmostEqual(sum(weights[:100]), 0.5)
        self.assertAlmostEqual(sum(weights[100:103]), 0.25)
        self.assertAlmostEqual(sum(weights[103:]), 0.25)
        self.assertEqual(sampler.num_samples, len(indices))
        self.assertTrue(sampler.replacement)
        self.assertEqual(sampler.weights.device.type, "cpu")

    def test_original_five_release_source_four_tasks_have_one_over_160_each(self):
        tasks = []
        indices = []
        for source in range(1, 9):
            for _ in range(20 if source == 4 else 1):
                idx = len(tasks)
                tasks.append({"task_index": idx, "task_id": idx + 1, "source_id": source, "task": f"Original task {idx}"})
                indices.extend([idx] * (100 if source == 4 else 10))
        sampler = self.api.build_sampler(indices, tasks)
        masses = {}
        for idx, weight in zip(indices, sampler.weights.tolist(), strict=True):
            masses[idx] = masses.get(idx, 0) + weight
        for task in tasks:
            expected = 1 / 160 if task["source_id"] == 4 else 1 / 8
            self.assertAlmostEqual(masses[task["task_index"]], expected)
        self.assertAlmostEqual(sum(masses[t["task_index"]] for t in tasks if t["source_id"] == 4), 1 / 8)

    def test_custom_weights_are_source_id_and_one_based_task_id(self):
        sampler = self.api.build_sampler([0, 1, 2], TASKS, source_weights={"1": 3, "2": 1}, task_weights={"1": 1, "2": 1, "3": 3})
        self.assertEqual(sampler.weights.tolist(), [0.75, 0.0625, 0.1875])

    def test_sampler_seed_reproducibility(self):
        first = self.api.build_sampler([0, 1, 2], TASKS, num_samples=50, seed=42)
        second = self.api.build_sampler([0, 1, 2], TASKS, num_samples=50, seed=42)
        self.assertEqual(list(first), list(second))

    def test_empty_missing_unknown_negative_and_boolean_task_indices_fail(self):
        for indices in ([], [0, 1], [0, 1, 3], [0, 1, -1], [0, 1, True], [0, 1, 2.0], [[0], [1], [2]]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                self.api.build_sampler(indices, TASKS)

    def test_mismatched_one_based_task_id_and_duplicate_tasks_fail(self):
        changed = copy.deepcopy(TASKS)
        changed[0]["task_id"] = 0
        for tasks in (changed, TASKS + [TASKS[0]], []):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                self.api.build_sampler([0, 1, 2], tasks)

    def test_invalid_missing_or_unallocated_weights_fail(self):
        for weights in ({1: -1, 2: 1}, {1: float("nan"), 2: 1}, {1: 1}, {1: 1, 2: 1, 3: 1}, {1: 0, 2: 0}, {1: True, 2: 1}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                self.api.build_sampler([0, 1, 2], TASKS, source_weights=weights)
        with self.assertRaises(ValueError):
            self.api.build_sampler([0, 1, 2], TASKS, task_weights={1: 1, 2: 0, 3: 0})
        with self.assertRaises(ValueError):
            self.api.build_sampler([0, 1, 2], TASKS, num_samples=0)

    def test_overflowing_weight_totals_raise_value_error(self):
        for kwargs in ({"source_weights": {1: 1e308, 2: 1e308}}, {"task_weights": {1: 1, 2: 1e308, 3: 1e308}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                try:
                    self.api.build_sampler([0, 1, 2], TASKS, **kwargs)
                except OverflowError:
                    self.fail("Nonfinite weight totals must be reported as a configuration ValueError")


class ReleaseReaderTests(unittest.TestCase):
    def setUp(self):
        self.api = import_helper("release_dataset")
        self.assertIsNotNone(self.api, "Standalone release_dataset.py has not been implemented")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for folder in ("configs", "training", "dataset/meta", "dataset/data"):
            (self.root / folder).mkdir(parents=True)
        self.write("configs/tasks.json", TASKS)
        self.write("configs/sources.json", [{"source_id": 1}, {"source_id": 2}])
        self.write("configs/splits.json", {"train_episode_indices": [0, 1], "val_episode_indices": [2]})
        self.write("configs/sampling.json", {"mode": "source_then_task", "source_weights": {"1": 1, "2": 1}, "task_weights": {"1": 1, "2": 1, "3": 1}})
        self.write("dataset/meta/info.json", {"fps": 30, "codebase_version": "v3.0", "total_tasks": 3, "total_episodes": 3, "total_frames": 4})
        self.write("dataset/meta/stats.json", {"action": {"mean": [999] * 7}})
        (self.root / "dataset/meta/tasks.parquet").touch()
        self.write("training/train_stats.json", {"action": {"mean": [0] * 7, "std": [1] * 7}, "observation.state": {"mean": [0] * 7, "std": [1] * 7}})
        self.columns = {"task_index": [0, 1, 2], "task_id": [1, 2, 3], "source_id": [1, 2, 2], "episode_index": [0, 1, 1], "source_episode_index": [0, 1, 1]}
        self.ds = types.SimpleNamespace(hf_dataset=self.columns, meta=types.SimpleNamespace(stats={"leaked": 999}))

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding="utf-8")

    def test_reader_passes_only_train_episodes_and_overrides_stats_with_numpy(self):
        import numpy as np
        delta = {"action": [0, 1 / 30]}
        with mock.patch.object(self.api, "_new_official_dataset", return_value=self.ds) as factory:
            ds, sampler = self.api.load_training_dataset(self.root, delta_timestamps=delta)
        self.assertIs(ds, self.ds)
        self.assertEqual(factory.call_args.kwargs["episodes"], [0, 1])
        self.assertEqual(factory.call_args.kwargs["root"], self.root / "dataset")
        self.assertEqual(factory.call_args.kwargs["delta_timestamps"], delta)
        self.assertEqual(factory.call_args.kwargs["video_backend"], "pyav")
        self.assertIsInstance(ds.meta.stats["action"]["mean"], np.ndarray)
        np.testing.assert_array_equal(ds.meta.stats["action"]["mean"], np.zeros(7))
        self.assertNotIn("leaked", ds.meta.stats)
        self.assertEqual(len(sampler.weights), 3)

    def test_overlapping_or_incomplete_splits_fail_before_reader_creation(self):
        for split in ({"train_episode_indices": [0, 1], "val_episode_indices": [1, 2]}, {"train_episode_indices": [], "val_episode_indices": [0, 1, 2]}, {"train_episode_indices": [0], "val_episode_indices": [2]}):
            self.write("configs/splits.json", split)
            with mock.patch.object(self.api, "_new_official_dataset") as factory:
                with self.assertRaises(ValueError):
                    self.api.load_training_dataset(self.root)
                factory.assert_not_called()

    def test_reader_that_silently_includes_validation_is_rejected(self):
        self.columns["episode_index"] = [0, 1, 2]
        with mock.patch.object(self.api, "_new_official_dataset", return_value=self.ds):
            with self.assertRaises(ValueError):
                self.api.load_training_dataset(self.root)

    def test_wrong_scalar_provenance_ids_are_rejected(self):
        for column, values in (("task_id", [0, 2, 3]), ("source_id", [1, 1, 2])):
            with self.subTest(column=column):
                wrong = dict(self.columns, **{column: values})
                self.ds.hf_dataset = wrong
                with mock.patch.object(self.api, "_new_official_dataset", return_value=self.ds):
                    with self.assertRaises(ValueError):
                        self.api.load_training_dataset(self.root)

    def test_missing_train_stats_never_falls_back_to_full_dataset_stats(self):
        (self.root / "training/train_stats.json").unlink()
        with mock.patch.object(self.api, "_new_official_dataset") as factory:
            with self.assertRaises(FileNotFoundError):
                self.api.load_training_dataset(self.root)
            factory.assert_not_called()

    def test_missing_source_episode_scalar_is_rejected(self):
        self.ds.hf_dataset = {key: values for key, values in self.columns.items() if key != "source_episode_index"}
        with mock.patch.object(self.api, "_new_official_dataset", return_value=self.ds):
            with self.assertRaises(ValueError):
                self.api.load_training_dataset(self.root)

    def test_unset_cache_locations_default_outside_release(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("HF_HOME", None)
            os.environ.pop("HF_DATASETS_CACHE", None)
            with mock.patch.object(self.api, "_new_official_dataset", return_value=self.ds):
                self.api.load_training_dataset(self.root)
            self.assertEqual(os.environ.get("HF_HOME"), str(self.root.parent / ".b601_cache/huggingface"))
            self.assertEqual(os.environ.get("HF_DATASETS_CACHE"), str(self.root.parent / ".b601_cache/datasets"))

    def test_explicit_cache_locations_are_preserved(self):
        with mock.patch.dict(os.environ, {"HF_HOME": "D:/custom/huggingface", "HF_DATASETS_CACHE": "D:/custom/datasets"}):
            with mock.patch.object(self.api, "_new_official_dataset", return_value=self.ds):
                self.api.load_training_dataset(self.root)
            self.assertEqual(os.environ["HF_HOME"], "D:/custom/huggingface")
            self.assertEqual(os.environ["HF_DATASETS_CACHE"], "D:/custom/datasets")

    def test_tensor_formatted_hf_columns_use_order_preserving_numpy_batch(self):
        import numpy as np
        requested = []
        values = self.columns

        class TensorFormattedHF:
            def select_columns(self, names):
                requested.append(tuple(names))
                return self

            def with_format(self, name):
                requested.append(name)
                return self

            def __getitem__(self, key):
                if isinstance(key, slice):
                    return {name: np.array(column) for name, column in values.items()}
                raise AssertionError("Avoid scalar Tensor column iteration for large HF datasets")

        rows = self.api.validate_row_identifiers(TensorFormattedHF(), TASKS)
        self.assertEqual(rows, self.columns)
        self.assertEqual(requested[1], "numpy")
        self.assertEqual(set(requested[0]), set(self.columns))

    def test_check_release_counts_numeric_rows_and_split_assignment_without_reader(self):
        checker = import_helper("check_release")
        self.assertIsNotNone(checker, "Standalone check_release.py has not been implemented")
        import pyarrow as pa
        import pyarrow.parquet as pq
        columns = {key: values + [values[0]] for key, values in self.columns.items()}
        columns["episode_index"][-1] = 2
        columns["source_episode_index"] = [0, 1, 1, 2]
        pq.write_table(pa.table(columns), self.root / "dataset/data/file-000.parquet")
        result = checker.check_release(self.root)
        self.assertEqual(result["total_frames"], 4)
        self.assertEqual(result["train_frames"], 3)
        self.assertEqual(result["val_frames"], 1)
        self.assertEqual(result["reader_samples"], 0)
        self.assertAlmostEqual(result["source_probability_mass"]["1"], 0.5)
        self.assertAlmostEqual(result["source_probability_mass"]["2"], 0.5)


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "Official reader integration needs requirements-release.txt")
class OfficialReaderFixtureTests(unittest.TestCase):
    def test_local_official_v3_reader_stats_split_sampling_and_images(self):
        """Exercise the actual pinned reader on eight tiny local frames."""
        import numpy as np
        import torch
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        torch.set_num_threads(1)
        api = import_helper("release_dataset")
        self.assertIsNotNone(api)
        with tempfile.TemporaryDirectory(dir=ASSETS) as directory, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Cannot enable progress bars:.*", category=UserWarning)
            root = Path(directory)
            for name in ("configs", "training"):
                (root / name).mkdir()
            features = {
                "observation.state": {"dtype": "float32", "shape": (7,), "names": None},
                "action": {"dtype": "float32", "shape": (7,), "names": None},
                "task_id": {"dtype": "int64", "shape": (1,), "names": None},
                "source_id": {"dtype": "int64", "shape": (1,), "names": None},
                "source_episode_index": {"dtype": "int64", "shape": (1,), "names": None},
                "observation.images.external": {"dtype": "image", "shape": (16, 16, 3), "names": ["height", "width", "channels"]},
                "observation.images.wrist": {"dtype": "image", "shape": (16, 16, 3), "names": ["height", "width", "channels"]},
            }
            writer = LeRobotDataset.create("local/release_fixture", fps=30, root=root / "dataset", features=features, use_videos=False, video_backend="pyav")
            for episode, idx in enumerate((0, 1, 2, 0)):
                for frame in range(2):
                    writer.add_frame({
                        "observation.state": np.full(7, episode, dtype=np.float32),
                        "action": np.full(7, episode + frame / 10, dtype=np.float32),
                        "task_id": np.array([idx + 1], dtype=np.int64),
                        "source_id": np.array([TASKS[idx]["source_id"]], dtype=np.int64),
                        "source_episode_index": np.array([episode], dtype=np.int64),
                        "observation.images.external": np.full((16, 16, 3), 100 + episode, dtype=np.uint8),
                        "observation.images.wrist": np.full((16, 16, 3), 150 + episode, dtype=np.uint8),
                        "task": TASKS[idx]["task"],
                    })
                writer.save_episode()
            writer.finalize()
            configs = {
                "tasks": TASKS, "sources": [{"source_id": 1}, {"source_id": 2}],
                "splits": {"train_episode_indices": [0, 1, 2], "val_episode_indices": [3]},
                "sampling": {"mode": "source_then_task"},
            }
            for name, value in configs.items():
                (root / "configs" / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
            stats = {key: {"mean": [17] * 7, "std": [2] * 7} for key in ("action", "observation.state")}
            (root / "training/train_stats.json").write_text(json.dumps(stats), encoding="utf-8")
            with mock.patch("socket.socket.connect", side_effect=AssertionError("Network access forbidden in local fixture")):
                ds, sampler = api.load_training_dataset(root, {"action": [0, 1 / 30]})
                self.assertEqual(len(ds), 6)
                self.assertEqual({int(value) for value in ds.hf_dataset["episode_index"]}, {0, 1, 2})
                self.assertAlmostEqual(sum(sampler.weights.tolist()[:2]), 0.5)
                self.assertIsInstance(ds.meta.stats["action"]["mean"], np.ndarray)
                np.testing.assert_array_equal(ds.meta.stats["action"]["mean"], np.full(7, 17))
                sample = ds[0]
                self.assertEqual(tuple(sample["action"].shape), (2, 7))
                self.assertEqual(tuple(sample["observation.images.external"].shape), (3, 16, 16))
                self.assertEqual(sample["task"], TASKS[0]["task"])
                checked = import_helper("check_release").check_release(root, reader_samples=2)
                self.assertEqual(checked["total_frames"], 8)
                self.assertEqual(checked["train_frames"], 6)
                self.assertEqual(checked["val_frames"], 2)
                self.assertEqual(checked["reader_samples"], 2)


if __name__ == "__main__":
    unittest.main()

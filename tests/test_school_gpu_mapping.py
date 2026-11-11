"""Scheduler/renderer mapping checks without GPU discovery or remote access."""
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "hpc/school/vulkan_devices.py"
SPEC = importlib.util.spec_from_file_location("school_vulkan_devices", PATH)
mapping = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mapping)


class MappingTests(unittest.TestCase):
    def test_maps_scheduler_ownership_then_distinct_vulkan_order(self):
        rows = [{"index": "2", "uuid": "GPU-first"}, {"index": "6", "uuid": "GPU-owned"}]
        gpu = mapping.allocated_gpu(rows, {"SLURM_JOB_GPUS": "6"})
        self.assertEqual(gpu["uuid"], "GPU-owned")
        self.assertEqual(mapping.renderer_index([
            {"uuid": "GPU-owned", "vulkan_index": 1},
            {"uuid": "GPU-first", "vulkan_index": 0}], gpu["uuid"]), 1)

    def test_uuid_allocation_is_supported(self):
        self.assertEqual(mapping.allocated_gpu([{"index": "6", "uuid": "GPU-owned"}],
                         {"SLURM_JOB_GPUS": "GPU-owned"})["index"], "6")

    def test_absent_multi_or_ambiguous_allocation_fails_closed(self):
        for spec in [None, "", "2,6", "unknown"]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                mapping.allocated_gpu([{"index": "2", "uuid": "GPU-first"}], {"SLURM_JOB_GPUS": spec})

    def test_unmatched_or_duplicate_vulkan_uuid_fails_closed(self):
        for rows in [[], [{"uuid": "GPU-other", "vulkan_index": 0}],
                     [{"uuid": "GPU-owned", "vulkan_index": 0}, {"uuid": "GPU-owned", "vulkan_index": 1}]]:
            with self.assertRaises(ValueError):
                mapping.renderer_index(rows, "GPU-owned")

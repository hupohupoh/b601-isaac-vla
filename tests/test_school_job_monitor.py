import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'hpc/school/launch_rgb.py'


class ProcessMappingTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('school_launch_rgb', SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_own_child_on_other_gpu_is_rejected(self):
        self.assertIsNotNone(self.module.process_conflict([('GPU-other', 123)], 'GPU-owned', 123))

    def test_other_job_on_other_gpu_is_ignored(self):
        self.assertIsNone(self.module.process_conflict([('GPU-other', 999), ('GPU-owned', 123)], 'GPU-owned', 123))

    def test_foreign_job_on_allocated_gpu_is_rejected(self):
        self.assertIsNotNone(self.module.process_conflict([('GPU-owned', 999)], 'GPU-owned', 123))

    def test_empty_process_inventory_is_not_claimed_as_gpu_execution(self):
        self.assertIsNone(self.module.process_conflict([], 'GPU-owned', 123))

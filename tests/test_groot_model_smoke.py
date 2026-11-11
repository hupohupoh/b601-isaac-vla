"""CPU-only checks for native GR00T metadata and guarded execution boundaries."""
import json
import importlib.util
import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "groot_model_smoke.py"
TAG = "oxe_droid_relative_eef_relative_joint"


class GrootBoundaryTests(unittest.TestCase):
    def run_case(self, extra=(), missing_state=False):
        self.assertTrue(SCRIPT.exists(), "The native GR00T smoke entry point is missing")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / "models" / "GR00T-N1.7-3B"
            model.mkdir(parents=True)
            modality = {
                "video": {"modality_keys": ["front", "wrist"], "delta_indices": [-15, 0]},
                "state": {"modality_keys": ["eef_9d", "gripper_position", "joint_position"], "delta_indices": [0]},
                "action": {"modality_keys": ["eef_9d", "gripper_position", "joint_position"], "delta_indices": [0, 1]},
                "language": {"modality_keys": ["instruction"], "delta_indices": [0]},
            }
            stats = {TAG: {"state": {}, "action": {}}}
            for key, width in [("eef_9d", 9), ("gripper_position", 1), ("joint_position", 7)]:
                for kind in ["state", "action"]:
                    stats[TAG][kind][key] = {"mean": [0.0] * width, "std": [1.0] * width}
            if missing_state:
                del stats[TAG]["state"]["joint_position"]
            (model / "config.json").write_text(json.dumps({"action_horizon": 2}))
            (model / "processor_config.json").write_text(json.dumps({"processor_kwargs": {"modality_configs": {TAG: modality}}}))
            (model / "statistics.json").write_text(json.dumps(stats))
            report_path = root / "report.json"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--project-root", str(root), "--output", str(report_path), *extra],
                env=env, capture_output=True, text=True, timeout=15,
            )
            return result, json.loads(report_path.read_text())

    def test_inspection_uses_actual_native_modalities_without_importing_torch(self):
        result, report = self.run_case()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["native_state_dim"], 17)
        self.assertEqual(report["state_dimensions"], {"eef_9d": 9, "gripper_position": 1, "joint_position": 7})
        self.assertEqual(report["video_history_frames"], 2)
        self.assertFalse(report["torch_imported"])
        self.assertFalse(report["b601_policy_validated"])

    def test_new_embodiment_is_not_manufactured(self):
        result, report = self.run_case(["--embodiment-tag", "NEW_EMBODIMENT"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("not supported", report["error"])
        self.assertFalse(report["torch_imported"])

    def test_missing_checkpoint_statistics_fail_before_model_import(self):
        result, report = self.run_case(missing_state=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("joint_position", report["error"])
        self.assertFalse(report["torch_imported"])

    def test_execution_requires_a_guard_selected_uuid(self):
        result, report = self.run_case(["--execute"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("UUID", report["error"])
        self.assertFalse(report["torch_imported"])

    def test_incomplete_cosmos_is_rejected_before_snapshot_or_torch(self):
        spec = importlib.util.spec_from_file_location("groot_smoke_cpu", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(callable(getattr(module, "validate_backbone_files", None)),
                        "Cosmos completeness validation is missing")
        with tempfile.TemporaryDirectory() as folder:
            backbone = Path(folder)
            (backbone / "config.json").write_text("{}")
            (backbone / "model.safetensors").write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                module.validate_backbone_files(backbone)

    def test_native_action_width_is_checked_beyond_upstream_horizon_check(self):
        spec = importlib.util.spec_from_file_location("groot_smoke_cpu", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(callable(getattr(module, "validate_native_action_widths", None)),
                        "Native action dimension validation is missing")
        with self.assertRaisesRegex(ValueError, "joint_position"):
            module.validate_native_action_widths(
                {"joint_position": SimpleNamespace(shape=(1, 40, 6))}, {"joint_position": 7})

    def test_local_backbone_override_changes_only_two_metadata_paths(self):
        spec = importlib.util.spec_from_file_location("groot_smoke_cpu", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(callable(getattr(module, "redirect_runtime_metadata", None)),
                        "Local-only metadata redirection is missing")
        config = {"model_name": "nvidia/Cosmos-Reason2-2B", "action_horizon": 40,
                  "diffusion_model_cfg": {"num_layers": 32}}
        processor = {"processor_kwargs": {"modality_configs": {TAG: {"state": [9, 1, 7]}}}}
        before = copy.deepcopy((config, processor))
        new_config, new_processor = module.redirect_runtime_metadata(config, processor, "/project/nvidia/Cosmos-Reason2-2B")
        self.assertEqual((config, processor), before)
        self.assertEqual(new_config["action_horizon"], 40)
        self.assertEqual(new_config["diffusion_model_cfg"], config["diffusion_model_cfg"])
        self.assertEqual(new_processor["processor_kwargs"]["modality_configs"], processor["processor_kwargs"]["modality_configs"])
        self.assertEqual(new_config["model_name"], new_processor["processor_kwargs"]["model_name"])


if __name__ == "__main__":
    unittest.main()

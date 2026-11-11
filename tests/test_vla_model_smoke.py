"""CPU checks for the model smoke's launch and evidence boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "vla_model_smoke.py"


class SmokeBoundaryTests(unittest.TestCase):
    def run_smoke(self, execute=False, visible=""):
        self.assertTrue(SCRIPT.exists(), "The bounded VLA smoke entry point is missing")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "models" / "SmolVLA-base"
            model.mkdir(parents=True)
            (model / "config.json").write_text(json.dumps({
                "input_features": {"observation.state": {"shape": [6]}},
                "output_features": {"action": {"shape": [6]}},
                "max_state_dim": 32,
            }))
            output = root / "report.json"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = visible
            command = [sys.executable, str(SCRIPT), "--project-root", str(root),
                       "--output", str(output)]
            if execute:
                command.append("--execute")
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
            return result, json.loads(output.read_text())

    def test_default_inspection_never_imports_torch_and_labels_synthetic_contract(self):
        result, report = self.run_smoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(report["torch_imported"])
        self.assertFalse(report["gpu_initialized"])
        self.assertTrue(report["synthetic_input"])
        self.assertFalse(report["b601_policy_validated"])
        self.assertEqual(report["synthetic_state_dim"], 6)
        self.assertEqual(report["native_state_dim"], 6)

    def test_execution_rejects_missing_gpu_uuid_before_torch_import(self):
        result, report = self.run_smoke(execute=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(report["status"], "not_started")
        self.assertFalse(report["torch_imported"])
        self.assertIn("UUID", report["error"])

    def test_execution_rejects_multiple_or_index_selected_gpus(self):
        for visible in ["2", "GPU-first,GPU-second"]:
            with self.subTest(visible=visible):
                result, report = self.run_smoke(execute=True, visible=visible)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(report["torch_imported"])

    def test_outside_output_is_rejected_without_creating_or_overwriting_files(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "project"
            root.mkdir()
            existing = parent / "other_project_report.json"
            existing.write_text("preserve existing report", encoding="utf-8")
            missing = parent / "other_project_new" / "report.json"
            for output in (existing, missing):
                with self.subTest(output=output.name, parent=output.parent.name):
                    result = subprocess.run(
                        [sys.executable, "-B", str(SCRIPT), "--project-root", str(root),
                         "--output", str(output)],
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(result.returncode, 2)
                    if output == existing:
                        self.assertEqual(existing.read_text(encoding="utf-8"), "preserve existing report")
                    else:
                        self.assertFalse(missing.parent.exists())
                    self.assertIn("Output must stay within the project", result.stderr)


if __name__ == "__main__":
    unittest.main()

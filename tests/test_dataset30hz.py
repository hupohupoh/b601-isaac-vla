"""Numeric and timestamp behavior that matters for recorded robot actions."""
from pathlib import Path
import sys
import unittest
import shutil
import subprocess
import tempfile
import importlib.util
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from b601_vla import dataset30hz as api


class Dataset30HzTests(unittest.TestCase):
    def test_native_jump_permission_cannot_enable_interpolation_over_jump(self):
        values = np.array([[0., 0.], [0., -4.]])
        with self.assertRaises(ValueError):
            api.check_measured_angle_jumps(values, 30)
        with self.assertRaises(ValueError):
            api.check_measured_angle_jumps(values, 25, allow_native_jumps=True)
        api.check_measured_angle_jumps(values, 30, allow_native_jumps=True)

    def test_arm_direction_flip_preserves_signed_motion_and_gripper(self):
        original = np.array([[1., -2., 3., -4., 5., -6., -270.], [-1., 2., -3., 4., -5., 6., 0.]])
        saved = original.copy()
        mapped = api.map_arm_actions(original, [3, 4, 5])
        np.testing.assert_array_equal(mapped[:, [0, 1, 5, 6]], original[:, [0, 1, 5, 6]])
        np.testing.assert_array_equal(mapped[:, 2:5], -original[:, 2:5])
        self.assertGreater(mapped[1, 2], 0)  # Must not use -abs on arm joints.
        np.testing.assert_array_equal(original, saved)

    def test_arm_mapping_rejects_gripper_axes_and_double_application(self):
        action = np.ones((2, 7))
        for axes in [[0], [7], [3, 3]]:
            with self.assertRaises(ValueError):
                api.map_arm_actions(action, axes)
        with self.assertRaises(ValueError):
            api.map_arm_actions(action, [1, 2, 6], already_mapped=True)
        np.testing.assert_array_equal(api.map_arm_actions(action, []), action)

    def test_gripper_negative_and_times_six_only_changes_gripper(self):
        state = np.array([[1., 2., -3., 4., -5., 6., 270.], [7., 8., 9., 10., 11., 12., -180.]])
        action = state.copy()
        action[:, -1] = [45., -30.]
        original_state, original_action = state.copy(), action.copy()
        s, a = api.map_gripper(state, action, action_scale=6)
        np.testing.assert_array_equal(s[:, :6], state[:, :6])
        np.testing.assert_array_equal(a[:, :6], action[:, :6])
        np.testing.assert_array_equal(s[:, -1], [-270., -180.])
        np.testing.assert_array_equal(a[:, -1], [-270., -180.])
        np.testing.assert_array_equal(state, original_state)
        np.testing.assert_array_equal(action, original_action)

    def test_already_motor_angle_sources_are_not_scaled_or_clipped(self):
        values = np.zeros((2, 7))
        values[:, -1] = [310.12, -270.]
        s, a = api.map_gripper(values, values, action_scale=1)
        np.testing.assert_array_equal(s[:, -1], [-310.12, -270.])
        np.testing.assert_array_equal(a[:, -1], [-310.12, -270.])
        values[0, -1] = 46.4
        _, scaled = api.map_gripper(values, values, action_scale=6)
        self.assertAlmostEqual(scaled[0, -1], -278.4)
        with self.assertRaises(ValueError):
            api.map_gripper(values, values, action_scale=-6)
        with self.assertRaises(ValueError):
            api.map_gripper(values, values, action_scale=6, already_mapped=True)

    def test_15_to_30_keeps_previous_image_and_action(self):
        positions, first = api.grid_positions(0, 3, 15)
        np.testing.assert_allclose(positions, [0, .5, 1, 1.5, 2, 2.5])
        self.assertEqual(first, 0)
        np.testing.assert_array_equal(api.previous_indices(positions, 3), [0, 0, 1, 1, 2, 2])

    def test_nonzero_25hz_episode_uses_global_grid(self):
        positions, first = api.grid_positions(457, 100, 25)
        self.assertEqual(first, 549)
        self.assertEqual(len(positions), 120)
        self.assertAlmostEqual(positions[0], .5)
        self.assertTrue(np.all(positions >= 0))
        self.assertTrue(np.all(positions < 100))

    def test_adjacent_episodes_do_not_overlap(self):
        for n in [1, 2, 3, 457, 1481]:
            a, first_a = api.grid_positions(0, n, 25)
            b, first_b = api.grid_positions(n, 37, 25)
            self.assertEqual(first_a + len(a), first_b)

    def test_measured_angle_interpolates_but_command_holds(self):
        q = np.array([[0., -270.], [10., 0.], [20., 10.]])
        positions = np.array([0., .5, 1., 1.5, 2., 2.5])
        np.testing.assert_allclose(api.sample_values(q, positions, linear=True)[:, 0], [0, 5, 10, 15, 20, 20])
        np.testing.assert_allclose(api.sample_values(q, positions, linear=False)[:, 0], [0, 0, 10, 10, 20, 20])

    def test_units_preserve_negative_and_beyond_180_motor_angles(self):
        q = np.array([[-270., 0., 180., 310.12]])
        actual = api.motor_radians(q, "degrees")
        np.testing.assert_allclose(np.rad2deg(actual), q, rtol=1e-7, atol=2e-5)
        self.assertLess(actual[0, 0], -np.pi)
        self.assertGreater(actual[0, 3], np.pi)
        with self.assertRaises(ValueError):
            api.motor_radians(q, "unknown")

    def test_camera_rename_also_updates_episode_stats_keys(self):
        original = {"videos/observation.images.main/file_index": 2,
                    "stats/observation.images.main/mean": [[[.1]]], "length": 10}
        renamed = api.rename_camera_keys(original, {"main": "external"})
        self.assertIn("videos/observation.images.external/file_index", renamed)
        self.assertIn("stats/observation.images.external/mean", renamed)
        self.assertEqual(original["length"], 10)

    def test_bad_frame_indices_are_rejected(self):
        with self.assertRaises(ValueError):
            api.check_frame_sequence(np.array([0, 1, 1]))
        api.check_frame_sequence(np.array([0, 1, 2]))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_decoded_25_to_30_video_matches_causal_global_grid(self):
        cache = Path(__file__).resolve().parents[1] / "cache" / "dataset_tests"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            source = Path(folder) / "source.mkv"
            out = Path(folder) / "out.mkv"
            rgb = np.broadcast_to((np.arange(25, dtype=np.uint8) * 8)[:, None, None, None], (25, 8, 8, 3)).copy()
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "8x8", "-framerate", "25", "-i", "pipe:0", "-c:v", "ffv1", "-y", str(source)], input=rgb.tobytes(), check=True)
            for start in [0, 7, 457]:
                subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-vf", api.video_filter(start, 25), "-fps_mode", "passthrough", "-c:v", "ffv1", "-y", str(out)], check=True)
                raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
                actual = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 8, 8, 3)
                positions, _ = api.grid_positions(start, 25, 25)
                expected = rgb[api.previous_indices(positions, 25)]
                np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "Export dependencies required")
    def test_export_probe_requests_codec_used_by_metadata(self):
        script = Path(__file__).resolve().parents[1] / "scripts/process_datasets_30hz.py"
        spec = importlib.util.spec_from_file_location("export30hz_test", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(module.subprocess, "check_output", return_value=b'{"streams":[{"codec_name":"h264"}]}') as run:
            module.probe("example.mp4")
            fields = run.call_args.args[0]
            selection = fields[fields.index("-show_entries") + 1]
            self.assertIn("codec_name", selection)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_15fps_cfr_mp4_duplicates_exact_previous_image(self):
        cache = Path(__file__).resolve().parents[1] / "cache" / "dataset_tests"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            source = Path(folder) / "source.mp4"
            out = Path(folder) / "out.mkv"
            rgb = np.broadcast_to((np.arange(15, dtype=np.uint8) * 12)[:, None, None, None], (15, 8, 8, 3)).copy()
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "8x8", "-framerate", "15", "-i", "pipe:0", "-c:v", "libx264rgb", "-crf", "0", "-preset", "ultrafast", "-y", str(source)], input=rgb.tobytes(), check=True)
            for start in [0, 7]:
                subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-vf", api.video_filter(start, 15), "-fps_mode", "passthrough", "-c:v", "ffv1", "-y", str(out)], check=True)
                raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
                actual = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 8, 8, 3)
                positions, _ = api.grid_positions(start, 15, 15)
                np.testing.assert_array_equal(actual, rgb[api.previous_indices(positions, 15)])


if __name__ == "__main__":
    unittest.main()

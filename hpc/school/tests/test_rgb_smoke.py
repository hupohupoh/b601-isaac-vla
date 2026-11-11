"""CPU-only boundary and real PNG-encoding checks; never import Isaac or NumPy."""
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib


SCRIPT = Path(__file__).resolve().parents[1] / "rgb_smoke.py"


class RGBSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SCRIPT.is_file():
            raise AssertionError("School RGB smoke implementation is missing")
        spec = importlib.util.spec_from_file_location("school_rgb_smoke_cpu", SCRIPT)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_import_does_not_load_gpu_or_image_frameworks(self):
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c",
             "import runpy,sys; runpy.run_path(sys.argv[1],run_name='cpu_inspection'); "
             "assert not any(k in sys.modules for k in ('isaacsim','omni','torch','numpy'))", str(SCRIPT)],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_active_gpu_required_and_negative_gpu_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "never_created"
            for extra in ([], ["--active-gpu", "-1"]):
                with self.subTest(extra=extra):
                    result = subprocess.run(
                        [sys.executable, "-I", "-B", str(SCRIPT), "--output-dir", str(output), *extra],
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(output.exists())

    def test_empty_black_and_full_red_frames_do_not_pass_cube_check(self):
        for data in (b"", bytes(8 * 8 * 3), bytes([200, 0, 0]) * 64):
            self.assertFalse(self.module.evaluate_rgb(data, 8, 8)["valid_rgb"])

    def test_outside_output_rejected_before_isaac_import_or_directory_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "must_not_exist"
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(SCRIPT), "--output-dir", str(output), "--active-gpu", "2"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("Output must stay within this project", result.stderr)
            self.assertFalse(output.exists())

    def test_unbounded_frame_or_warmup_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "must_not_exist"
            for option, value in (("--frames", "2"), ("--frames", "61"), ("--warmup", "29"), ("--warmup", "61")):
                result = subprocess.run(
                    [sys.executable, "-I", "-B", str(SCRIPT), "--output-dir", str(output),
                     "--active-gpu", "2", option, value], capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("frames in [3,60]", result.stderr)
                self.assertFalse(output.exists())

    def test_central_red_object_is_accepted_but_far_corner_is_rejected(self):
        for start, expected in ((3, True), (0, False)):
            rgb = bytearray([30, 30, 30] * 64)
            for y in range(start, start + 2):
                for x in range(start, start + 2):
                    i = (y * 8 + x) * 3
                    rgb[i:i + 3] = bytes((200, 10, 10))
            self.assertEqual(self.module.evaluate_rgb(bytes(rgb), 8, 8)["valid_rgb"], expected)

    def test_png_round_trip_pixel_bytes_and_dimensions(self):
        rgb = bytes(range(48))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            self.module.write_png(path, rgb, 4, 4)
            data = path.read_bytes()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II", data[16:24]), (4, 4))
        offset, compressed = 8, b""
        while offset < len(data):
            size = struct.unpack(">I", data[offset:offset + 4])[0]
            kind = data[offset + 4:offset + 8]
            payload = data[offset + 8:offset + 8 + size]
            actual_crc = struct.unpack(">I", data[offset + 8 + size:offset + 12 + size])[0]
            self.assertEqual(zlib.crc32(kind + payload) & 0xFFFFFFFF, actual_crc)
            if kind == b"IDAT":
                compressed += payload
            offset += 12 + size
        decoded = zlib.decompress(compressed)
        self.assertEqual(decoded, b"".join(b"\0" + rgb[y * 12:(y + 1) * 12] for y in range(4)))

    def test_pass_requires_three_valid_frames_and_no_error(self):
        valid = {"valid_rgb": True}
        self.assertFalse(self.module.passed_capture([valid, valid]))
        self.assertTrue(self.module.passed_capture([valid] * 3))
        self.assertFalse(self.module.passed_capture([valid] * 3, error="render failed"))


if __name__ == "__main__":
    unittest.main()

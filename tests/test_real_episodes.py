"""Unit and integration tests for real B601-DM 48V EpisodeStore conversion & training adapters."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from b601_vla.real_episodes import (  # noqa: E402
    EXPECTED_UNITS,
    discover_real_episodes,
    labeled_frames,
    plan_real_split,
    validate_real_episode,
)


def _write_fake_episode(
    root: Path,
    ep_name: str,
    *,
    source_demo_id: str,
    task: str,
    num_frames: int = 12,
    size: tuple[int, int] = (160, 90),
    simulation: bool = False,
    jitter_frame: int | None = 3,
    feedback_valid: bool = True,
    review_status: str = "approved",
) -> Path:
    ep_dir = root / ep_name
    for cam in ("front", "wrist"):
        (ep_dir / "frames" / cam).mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(num_frames):
        ts = round(i / 30.0, 6)
        src_ts = ts + (0.025 if (jitter_frame is not None and i == jitter_frame) else 0.0)
        rel_imgs = {}
        for cam_idx, cam in enumerate(("front", "wrist")):
            rel = f"frames/{cam}/{i:06d}.jpg"
            arr = np.full((size[1], size[0], 3), (i * 15 + cam_idx * 40) % 255, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(ep_dir / rel, format="JPEG")
            rel_imgs[cam] = rel
        state = [round(0.05 * i + 0.01 * j, 5) for j in range(6)] + [round(min(1.0, 0.1 * i), 5)]
        frames.append(
            {
                "timestamp": ts,
                "source_timestamp": src_ts,
                "state": state,
                "action": state,
                "gripper_target": round(1.0 if i % 2 == 0 else 0.0, 3),
                "feedback_valid": feedback_valid,
                "mode": "teaching",
                "camera_timestamps": {"front": ts, "wrist": ts},
                "images": rel_imgs,
            }
        )
    (ep_dir / "frames.jsonl").write_text(
        "\n".join(json.dumps(f) for f in frames) + "\n", encoding="utf-8"
    )
    meta = {
        "id": ep_name,
        "task": task,
        "simulation": simulation,
        "source_demo_id": source_demo_id,
        "collection_kind": "teaching",
        "fps": 30,
        "camera_names": ["front", "wrist"],
        "units": EXPECTED_UNITS,
        "status": "finished",
        "success": True,
        "review_status": review_status,
        "frame_count": num_frames,
    }
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ep_dir


class RealEpisodeValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "episodes"
        self.root.mkdir()

    def test_accepts_source_timestamp_jitter_with_audit_warning(self):
        ep_dir = _write_fake_episode(
            self.root,
            "ep_jitter",
            source_demo_id="src_1",
            task="Pick up the white block and place it on A1.",
            jitter_frame=4,
        )
        rep = validate_real_episode(ep_dir)
        self.assertTrue(rep["valid"], rep["errors"])
        self.assertGreaterEqual(rep["jitter"]["out_of_band_count"], 1)
        self.assertTrue(any("source_timestamp" in w for w in rep["warnings"]))

    def test_rejects_bad_feedback_simulation_and_unapproved(self):
        bad_fb = _write_fake_episode(
            self.root, "ep_bad_fb", source_demo_id="s1", task="Pick up the white block and place it on A1.", feedback_valid=False
        )
        sim_ep = _write_fake_episode(
            self.root, "ep_sim", source_demo_id="s2", task="Pick up the white block and place it on A1.", simulation=True
        )
        pending = _write_fake_episode(
            self.root, "ep_pend", source_demo_id="s3", task="Pick up the white block and place it on A1.", review_status="pending"
        )
        self.assertFalse(validate_real_episode(bad_fb)["valid"])
        self.assertFalse(validate_real_episode(sim_ep, allow_simulation=False)["valid"])
        self.assertTrue(validate_real_episode(sim_ep, allow_simulation=True)["valid"])
        self.assertFalse(validate_real_episode(pending)["valid"])

    def test_labeled_frames_predicts_next_arm_and_current_gripper_target(self):
        ep_dir = _write_fake_episode(
            self.root, "ep_lbl", source_demo_id="s1", task="Pick up the white block and place it on B2.", num_frames=4
        )
        meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
        with (ep_dir / "frames.jsonl").open(encoding="utf-8") as stream:
            raw = [json.loads(line) for line in stream]
        out = labeled_frames(meta, raw)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0]["action"][:6], raw[1]["state"][:6])
        self.assertEqual(out[0]["action"][6], raw[0]["gripper_target"])

    def test_lineage_safe_split_covers_tasks_without_leakage(self):
        for s_idx in range(4):
            for t_name in ("A1", "B2"):
                _write_fake_episode(
                    self.root,
                    f"src{s_idx}_{t_name}",
                    source_demo_id=f"src_{s_idx}",
                    task=f"Pick up the white block and place it on {t_name}.",
                    num_frames=5,
                )
        valid, invalid = discover_real_episodes(self.root)
        self.assertEqual(invalid, [])
        split = plan_real_split(valid, val_fraction=0.25, seed=42)
        train_sources = {valid[i]["meta"]["source_demo_id"] for i in split["train_episode_indices"]}
        val_sources = {valid[i]["meta"]["source_demo_id"] for i in split["val_episode_indices"]}
        self.assertTrue(train_sources.isdisjoint(val_sources))
        train_tasks = {valid[i]["meta"]["task"] for i in split["train_episode_indices"]}
        val_tasks = {valid[i]["meta"]["task"] for i in split["val_episode_indices"]}
        self.assertEqual(train_tasks, val_tasks)


class RealTrainingAdapterTests(unittest.TestCase):
    def test_native_720p_is_default_in_converter_and_sync(self):
        import convert_real_episodes_to_release as conv
        import sync_real_episodes_to_wmh as sync

        c_args = conv.parse_args(["--episodes-root", "dummy", "--validate-only"])
        self.assertEqual(c_args.video_width, 0)
        self.assertEqual(c_args.video_height, 0)
        self.assertEqual(conv._resolve_target_size((720, 1280), c_args.video_width, c_args.video_height), (720, 1280))

        s_args = sync.parse_args([])
        self.assertEqual(s_args.video_width, 0)
        self.assertEqual(s_args.video_height, 0)

    def test_sync_resumable_upload_verifies_prefix_and_skips_complete(self):
        import sync_real_episodes_to_wmh as sync

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            tar_file = Path(tmp) / "sample.tar"
            payload = b"0123456789abcdef" * 32
            tar_file.write_bytes(payload)
            full_sha = sync._sha256_file(tar_file)
            prefix_sha = sync._sha256_file(tar_file, max_bytes=128)

            # Matching prefix -> uses sftp reput, then verifies complete
            states = [(128, prefix_sha), (len(payload), full_sha)]
            batches = []
            with (
                mock.patch.object(sync, "_remote_file_state", side_effect=states),
                mock.patch.object(sync, "_sftp_batch", side_effect=lambda h, b: batches.append(b)),
                mock.patch.object(sync, "_ssh") as mock_ssh,
            ):
                sync._upload_resumable(tar_file, "wmh", "/remote/sample.tar", expected_sha256=full_sha)
            self.assertEqual(len(batches), 1)
            self.assertIn('reput "sample.tar" "/remote/sample.tar"', batches[0])
            mock_ssh.assert_not_called()

            # Mismatched prefix -> deletes remote partial file and uses put
            states_bad = [(128, "0" * 64), (len(payload), full_sha)]
            batches_bad = []
            with (
                mock.patch.object(sync, "_remote_file_state", side_effect=states_bad),
                mock.patch.object(sync, "_sftp_batch", side_effect=lambda h, b: batches_bad.append(b)),
                mock.patch.object(sync, "_ssh") as mock_ssh,
            ):
                sync._upload_resumable(tar_file, "wmh", "/remote/sample.tar", expected_sha256=full_sha)
            self.assertEqual(len(batches_bad), 1)
            self.assertIn('put "sample.tar" "/remote/sample.tar"', batches_bad[0])
            mock_ssh.assert_called_once()

    @unittest.skipUnless(
        importlib.util.find_spec("pyarrow"),
        "Training adapter import test requires pyarrow",
    )
    def test_smolvla_real_wrapper_enforces_full_finetuning(self):
        import train_b601_real_smolvla as real_smol

        fake_cfg = types.SimpleNamespace(
            use_peft=True,
            freeze_vision_encoder=True,
            train_expert_only=True,
            train_state_proj=False,
        )
        wrapped = real_smol._full_finetune_policy_config(lambda a, m, p: (fake_cfg, "base", "vlm"))
        cfg, _, _ = wrapped(None, None, None)
        self.assertFalse(cfg.use_peft)
        self.assertFalse(cfg.freeze_vision_encoder)
        self.assertFalse(cfg.train_expert_only)
        self.assertTrue(cfg.train_state_proj)

    @unittest.skipUnless(
        importlib.util.find_spec("pyarrow"),
        "Training adapter import test requires pyarrow",
    )
    def test_real_pi05_and_smolvla_parse_and_patch_front_wrist(self):
        import train_b601_v1 as base
        import train_b601_real_pi05_lora as real_pi05
        import train_b601_real_smolvla as real_smol

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            project = Path(tmp)
            rel = project / "datasets/b601_real_v1/configs"
            rel.mkdir(parents=True)
            (rel / "tasks.json").write_text(
                json.dumps([{"task_id": i + 1, "task_index": i, "task": f"T{i}", "source_id": 1} for i in range(9)]),
                encoding="utf-8",
            )
            args_pi = real_pi05.parse_real_args(
                ["--project-root", str(project), "--run-name", "pi05_b601_real_lora_test", "--check-only"]
            )
            self.assertEqual(args_pi.release_root, (project / "datasets/b601_real_v1").resolve())
            real_pi05._patch_base_for_real(args_pi.release_root)
            self.assertEqual(
                base.MODEL_KEYS,
                ("observation.state", "action", "observation.images.front", "observation.images.wrist"),
            )
            self.assertEqual(base.VAL_FRAMES_PER_SOURCE, 144)

            args_sm = real_smol.parse_real_args(
                ["--project-root", str(project), "--run-name", "smolvla_b601_real_test", "--estimated-vram-gb", "14.0", "--check-only"]
            )
            self.assertEqual(args_sm.release_root, (project / "datasets/b601_real_v1").resolve())
            self.assertEqual(args_sm.target_gpus, 1)

            args_sm_two = real_smol.parse_real_args(
                ["--project-root", str(project), "--run-name", "smolvla_b601_real_test", "--estimated-vram-gb", "95.0", "--check-only"]
            )
            self.assertEqual(args_sm_two.target_gpus, 2)

            with self.assertRaises(ValueError):
                real_pi05.parse_real_args(
                    ["--project-root", str(project), "--run-name", "wrong_prefix", "--check-only"]
                )
            with self.assertRaises(ValueError):
                real_pi05.parse_real_args(
                    [
                        "--project-root",
                        str(project),
                        "--run-name",
                        "pi05_b601_real_lora_test",
                        "--resume-checkpoint",
                        str(project / "outputs/train/x"),
                    ]
                )

    @unittest.skipUnless(
        importlib.util.find_spec("pyarrow") and importlib.util.find_spec("av"),
        "Full release conversion test requires pyarrow and av",
    )
    def test_end_to_end_subset_conversion_and_optional_reader(self):
        import convert_real_episodes_to_release as conv

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            eps = root / "episodes"
            out = root / "release"
            for s_idx in range(2):
                _write_fake_episode(
                    eps,
                    f"ep_{s_idx}_A1",
                    source_demo_id=f"src_{s_idx}",
                    task="Pick up the white block and place it on A1.",
                    num_frames=8,
                    size=(160, 90),
                )
            argv = [
                "--episodes-root",
                str(eps),
                "--output",
                str(out),
                "--video-width",
                "160",
                "--video-height",
                "90",
            ]
            if importlib.util.find_spec("lerobot"):
                argv.append("--verify-reader")
            rc = conv.main(argv)
            self.assertEqual(rc, 0)
            info = json.loads((out / "dataset/meta/info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["fps"], 30)
            self.assertEqual(info["total_episodes"], 2)
            self.assertEqual(info["total_frames"], 14)  # 2 * (8 - 1) labeled frames
            self.assertIn("observation.images.front", info["features"])
            self.assertIn("observation.images.wrist", info["features"])
            tstats = json.loads((out / "training/train_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(len(tstats["action"]["q01"]), 7)
            self.assertEqual(len(tstats["observation.state"]["q99"]), 7)


if __name__ == "__main__":
    unittest.main()

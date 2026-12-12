"""Real B601-DM 48V PI0.5 LoRA training entry point (`front` + `wrist`, 30 Hz).

Reuses the verified `train_b601_v1` native training hooks and `train_b601_pi05_lora`
LoRA runtime without modifying existing Isaac Sim / public-data scripts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import train_b601_v1 as base
import train_b601_pi05_lora as lora

REAL_MODEL_KEYS = ("observation.state", "action", "observation.images.front", "observation.images.wrist")
REAL_RUN_PREFIX = "pi05_b601_real_lora_"
DEFAULT_ESTIMATED_VRAM_GB = 13.5


def _patch_base_for_real(release_root: Path | None = None) -> None:
    base.MODEL_KEYS = REAL_MODEL_KEYS
    base.MAX_STEPS = 20_000
    override = os.environ.get("B601_VAL_FRAMES_PER_SOURCE")
    if override:
        base.VAL_FRAMES_PER_SOURCE = int(override)
    elif release_root is not None and (release_root / "configs/tasks.json").is_file():
        tasks = json.loads((release_root / "configs/tasks.json").read_text(encoding="utf-8"))
        # 16 validation frames per task ensures balanced evaluation across all A1..C3 targets.
        base.VAL_FRAMES_PER_SOURCE = max(144, len(tasks) * 16)
    else:
        base.VAL_FRAMES_PER_SOURCE = 144


def parse_real_args(argv=None):
    vram_parser = argparse.ArgumentParser(add_help=False)
    vram_parser.add_argument("--estimated-vram-gb", type=float, default=None)
    vram_ns, remaining = vram_parser.parse_known_args(argv)
    est = vram_ns.estimated_vram_gb
    if est is None and os.environ.get("B601_ESTIMATED_VRAM_GB"):
        est = float(os.environ["B601_ESTIMATED_VRAM_GB"])
    if est is None:
        est = DEFAULT_ESTIMATED_VRAM_GB
    if not math.isfinite(est) or est <= 0:
        raise ValueError("--estimated-vram-gb must be finite and positive")

    args = base.parse_args(remaining)
    args.estimated_vram_gb = float(est)
    args.target_gpus = 2 if args.estimated_vram_gb > 80.0 else 1
    if args.release_root == (args.project_root / "datasets/b601_dataset_v1").resolve():
        env_release = os.environ.get("B601_REAL_RELEASE")
        args.release_root = (
            Path(env_release).resolve() if env_release else (args.project_root / "datasets/b601_real_v1").resolve()
        )
    if not args.run_name.startswith(REAL_RUN_PREFIX):
        raise ValueError(f"Real-robot PI0.5 LoRA run_name must start with {REAL_RUN_PREFIX!r}")
    if args.resume_checkpoint is not None:
        raise ValueError("PI0.5 LoRA starts fresh from pi05_base; set --steps directly instead of --resume-checkpoint")
    return args


def _write_selection_report(args, manifest: dict) -> Path:
    out_dir = args.project_root / "reports/real_pi05_lora"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{args.run_name}.selection.json"
    features = manifest["info"]["features"]
    payload = {
        "dataset": str(args.release_root),
        "cameras": list(REAL_MODEL_KEYS[2:]),
        "input_image_shapes": {key: features[key]["shape"] for key in REAL_MODEL_KEYS[2:]},
        "policy_image_resolution": [224, 224],
        "tasks": [t["task"] for t in manifest["tasks"]],
        "train_episodes": len(manifest["splits"]["train_episode_indices"]),
        "val_episodes": len(manifest["splits"]["val_episode_indices"]),
        "total_frames": manifest["info"]["total_frames"],
        "fps": manifest["info"]["fps"],
        "gripper_polarity": "0=closed, 1=open",
        "fine_tuning_mode": "lora",
        "lora_r": 16,
        "lora_alpha": 16,
        "estimated_vram_gb": args.estimated_vram_gb,
        "target_gpus": args.target_gpus,
        "start": "PI05 pretrained + LoRA rank16 (strict load, no random fallback)",
        "step_limit": args.steps,
    }
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def main(argv=None) -> int:
    args = parse_real_args(argv)
    _patch_base_for_real(args.release_root)

    # Restore original base._load_release_helper to load real release's training/release_dataset.py
    helper = base._load_release_helper(args.release_root)
    manifest = helper.read_release_config(args.release_root)
    _write_selection_report(args, manifest)

    lora.configure_runtime(args, helper)
    original_parse = base.parse_args
    original_check_context = base.check_context

    def real_check_context(ctx):
        checked = original_check_context(ctx)
        checked["policy_loader_plan"].update(
            {
                "input_image_shapes": {
                    key: list(ctx.cfg.policy.input_features[key].shape) for key in REAL_MODEL_KEYS[2:]
                },
                "policy_image_resolution": list(getattr(ctx.cfg.policy, "image_resolution", (224, 224))),
                "fine_tuning_mode": "lora",
                "estimated_vram_gb": args.estimated_vram_gb,
                "target_gpus": args.target_gpus,
            }
        )
        return checked

    base.parse_args = lambda _argv=None: args
    base.check_context = real_check_context
    try:
        return base.main(argv)
    finally:
        base.parse_args = original_parse
        base.check_context = original_check_context


if __name__ == "__main__":
    raise SystemExit(main())

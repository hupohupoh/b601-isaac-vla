"""Real B601-DM 48V SmolVLA FULL fine-tuning entry point (`front` + `wrist`, 30 Hz).

Reuses `train_b601_v1` without touching existing Isaac Sim / public-data scripts,
while explicitly overriding `SmolVLA-base/config.json` (`freeze_vision_encoder=True`,
`train_expert_only=True`) so the entire vision encoder, VLM backbone, state
projection, and action expert are trained end-to-end (`use_peft=False`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import train_b601_v1 as base
from train_b601_real_pi05_lora import REAL_MODEL_KEYS, _patch_base_for_real

REAL_SMOL_PREFIX = "smolvla_b601_real_"
DEFAULT_ESTIMATED_VRAM_GB = 10.0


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
    if not args.run_name.startswith(REAL_SMOL_PREFIX):
        raise ValueError(f"Real-robot SmolVLA run_name must start with {REAL_SMOL_PREFIX!r}")
    return args


def _full_finetune_policy_config(original_policy_config):
    def wrapped(args, manifest, apis):
        config, base_model, vlm = original_policy_config(args, manifest, apis)
        config.use_peft = False
        config.freeze_vision_encoder = False
        config.train_expert_only = False
        config.train_state_proj = True
        return config, base_model, vlm

    return wrapped


def _write_selection_report(args, manifest: dict) -> Path:
    out_dir = args.project_root / "reports/real_smolvla"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{args.run_name}.selection.json"
    features = manifest["info"]["features"]
    payload = {
        "dataset": str(args.release_root),
        "cameras": list(REAL_MODEL_KEYS[2:]),
        "input_image_shapes": {key: features[key]["shape"] for key in REAL_MODEL_KEYS[2:]},
        "policy_resize_imgs_with_padding": [512, 512],
        "tasks": [t["task"] for t in manifest["tasks"]],
        "train_episodes": len(manifest["splits"]["train_episode_indices"]),
        "val_episodes": len(manifest["splits"]["val_episode_indices"]),
        "total_frames": manifest["info"]["total_frames"],
        "fps": manifest["info"]["fps"],
        "gripper_polarity": "0=closed, 1=open",
        "fine_tuning_mode": "full",
        "use_peft": False,
        "freeze_vision_encoder": False,
        "train_expert_only": False,
        "train_state_proj": True,
        "estimated_vram_gb": args.estimated_vram_gb,
        "target_gpus": args.target_gpus,
        "gradient_accumulation_steps": int(os.environ.get("B601_SMOLVLA_ACCUM", "1")),
        "step_limit": args.steps,
    }
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def _verify_full_finetune_model(ctx) -> dict:
    """CPU-only verification of full fine-tuning flags, param counts, and 720P resize."""
    policy_cfg = ctx.cfg.policy
    if policy_cfg.use_peft:
        raise ValueError("Real SmolVLA entry point must run full fine-tuning (use_peft=False)")
    if policy_cfg.freeze_vision_encoder or policy_cfg.train_expert_only or not policy_cfg.train_state_proj:
        raise ValueError(
            "SmolVLA full fine-tuning requires freeze_vision_encoder=False, "
            "train_expert_only=False, train_state_proj=True"
        )

    policy = ctx.model_loader()
    try:
        total_params = sum(p.numel() for p in policy.parameters())
        trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        if trainable_params <= 0 or trainable_params / total_params < 0.80:
            raise ValueError(
                f"Expected SmolVLA full fine-tuning (>80% trainable), got {trainable_params}/{total_params}"
            )
        pre, _ = ctx.processor_factory()
        batch = ctx.apis.torch.utils.data.default_collate([base._ModelRows(ctx.train)[0]])
        processed = pre(batch)
        imgs, _ = policy.prepare_images(processed)
        resized_shapes = [list(img.shape) for img in imgs]
    finally:
        del policy

    summary = {
        "fine_tuning_mode": "full",
        "use_peft": bool(policy_cfg.use_peft),
        "freeze_vision_encoder": bool(policy_cfg.freeze_vision_encoder),
        "train_expert_only": bool(policy_cfg.train_expert_only),
        "train_state_proj": bool(policy_cfg.train_state_proj),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "trainable_percent": round(100.0 * trainable_params / total_params, 2),
        "input_image_shapes": {
            key: list(policy_cfg.input_features[key].shape) for key in REAL_MODEL_KEYS[2:]
        },
        "resize_imgs_with_padding": list(policy_cfg.resize_imgs_with_padding or []),
        "prepared_image_tensor_shapes": resized_shapes,
    }
    print(json.dumps({"smolvla_full_finetune_model_check": summary}, indent=2), flush=True)
    return summary


def main(argv=None) -> int:
    args = parse_real_args(argv)
    _patch_base_for_real(args.release_root)

    helper = base._load_release_helper(args.release_root)
    manifest = helper.read_release_config(args.release_root)
    _write_selection_report(args, manifest)

    original_parse = base.parse_args
    original_prepare = base.prepare
    original_policy_config = base._policy_config
    original_check_context = base.check_context
    original_load_helper = base._load_release_helper

    def configured_prepare(*a, **kw):
        ctx = original_prepare(*a, **kw)
        accum = int(os.environ.get("B601_SMOLVLA_ACCUM", "1"))
        if accum < 1:
            raise ValueError("B601_SMOLVLA_ACCUM must be >= 1")
        ctx.cfg.accelerator.gradient_accumulation.steps = accum
        workers = int(os.environ.get("B601_SMOLVLA_WORKERS", "0"))
        if workers < 0:
            raise ValueError("B601_SMOLVLA_WORKERS must be >= 0")
        ctx.cfg.num_workers = workers
        ctx.cfg.persistent_workers = workers > 0
        return ctx

    def real_check_context(ctx):
        checked = original_check_context(ctx)
        checked["policy_loader_plan"].update(
            {
                "architecture": "SmolVLA",
                "fine_tuning_mode": "full",
                "use_peft": bool(ctx.cfg.policy.use_peft),
                "freeze_vision_encoder": bool(ctx.cfg.policy.freeze_vision_encoder),
                "train_expert_only": bool(ctx.cfg.policy.train_expert_only),
                "train_state_proj": bool(ctx.cfg.policy.train_state_proj),
                "resize_imgs_with_padding": list(ctx.cfg.policy.resize_imgs_with_padding or []),
                "input_image_shapes": {
                    key: list(ctx.cfg.policy.input_features[key].shape) for key in REAL_MODEL_KEYS[2:]
                },
                "estimated_vram_gb": args.estimated_vram_gb,
                "target_gpus": args.target_gpus,
                "gradient_accumulation_steps": int(ctx.cfg.accelerator.gradient_accumulation.steps),
            }
        )
        if ctx.args.check_only:
            checked["model_parameter_check"] = _verify_full_finetune_model(ctx)
        return checked

    base.parse_args = lambda _argv=None: args
    base.prepare = configured_prepare
    base._policy_config = _full_finetune_policy_config(original_policy_config)
    base.check_context = real_check_context
    base._load_release_helper = lambda _root: helper
    try:
        return base.main(argv)
    finally:
        base.parse_args = original_parse
        base.prepare = original_prepare
        base._policy_config = original_policy_config
        base.check_context = original_check_context
        base._load_release_helper = original_load_helper


if __name__ == "__main__":
    raise SystemExit(main())

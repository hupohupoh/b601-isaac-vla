"""Real B601-DM 48V PI0.5 FULL fine-tuning (VLM + Action Expert, 2-GPU FSDP2, `front` + `wrist`, 30 Hz)."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import train_b601_pi05_purple as pi05
import train_b601_real_pi05_lora as real_lora
import train_b601_v1 as base

REAL_MODEL_KEYS = real_lora.REAL_MODEL_KEYS
REAL_FULL_PREFIX = "pi05_b601_real_full_"
DEFAULT_ESTIMATED_VRAM_GB = 96.0
# Use GemmaMLP ZeRO-2 sharding (reshard_after_forward=False) so nested gradient checkpoint
# recomputation during backward never hits mixed DTensor/Tensor inside vision or decoder layers.
DEFAULT_FSDP_WRAP_MODULES = ("GemmaMLP",)


def parse_full_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--estimated-vram-gb", type=float, default=None)
    parser.add_argument("--action-expert-only", action="store_true")
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--decay-lr", type=float, default=2.5e-6)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--decay-steps", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    ns, remaining = parser.parse_known_args(argv)

    est = ns.estimated_vram_gb
    if est is None and os.environ.get("B601_ESTIMATED_VRAM_GB"):
        est = float(os.environ["B601_ESTIMATED_VRAM_GB"])
    if est is None:
        est = DEFAULT_ESTIMATED_VRAM_GB
    if not math.isfinite(est) or est <= 0:
        raise ValueError("--estimated-vram-gb must be finite and positive")

    args = base.parse_args(remaining)
    args.estimated_vram_gb = float(est)
    args.target_gpus = 2 if args.estimated_vram_gb > 80.0 else 1
    args.action_expert_only = ns.action_expert_only
    if args.action_expert_only and args.resume_checkpoint is not None:
        parser.error("--action-expert-only does not support resume")
    args.lr = float(ns.lr)
    args.decay_lr = float(ns.decay_lr)
    args.warmup_steps = ns.warmup_steps
    args.decay_steps = ns.decay_steps
    args.grad_accum = int(ns.grad_accum if ns.grad_accum is not None else os.environ.get("B601_PI05_ACCUM", "1"))
    args.num_workers = int(ns.num_workers if ns.num_workers is not None else os.environ.get("B601_PI05_WORKERS", "4"))

    if not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.decay_lr) and args.decay_lr >= 0):
        raise ValueError("--lr must be > 0 and --decay-lr must be >= 0")
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be >= 1")
    if not 0 <= args.num_workers <= 8:
        raise ValueError("--num-workers must be in [0, 8]")

    if args.release_root == (args.project_root / "datasets/b601_dataset_v1").resolve():
        env_release = os.environ.get("B601_REAL_RELEASE")
        args.release_root = (
            Path(env_release).resolve() if env_release else (args.project_root / "datasets/b601_real_v2").resolve()
        )
    if not args.run_name.startswith(REAL_FULL_PREFIX):
        raise ValueError(f"Real-robot PI0.5 full-FT run_name must start with {REAL_FULL_PREFIX!r}")
    return args


def _validate_multi_gpu_uuids(expected_gpus: int) -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    uuids = [u.strip() for u in raw.split(",") if u.strip()]
    uuid_re = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
    if len(uuids) != expected_gpus or not all(uuid_re.fullmatch(u) for u in uuids):
        raise ValueError(
            f"Expected {expected_gpus} full GPU UUID(s) in CUDA_VISIBLE_DEVICES, got {raw!r}"
        )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != expected_gpus:
        raise ValueError(f"WORLD_SIZE ({world_size}) must match target_gpus ({expected_gpus})")
    return uuids


def _check_action_expert_policy(policy):
    trainable_prefixes = (
        "model.paligemma_with_expert.gemma_expert.",
        "model.action_in_proj.",
        "model.action_out_proj.",
        "model.time_mlp_in.",
        "model.time_mlp_out.",
    )
    counts = dict.fromkeys(trainable_prefixes, 0)
    frozen = 0
    for name, param in policy.named_parameters():
        prefix = next((part for part in trainable_prefixes if name.startswith(part)), None)
        if param.requires_grad != (prefix is not None):
            raise RuntimeError(f"Unexpected action-expert freeze state for {name}")
        if prefix is None:
            frozen += param.numel()
        else:
            counts[prefix] += param.numel()
    if not frozen or not all(counts.values()):
        raise RuntimeError(f"Missing action-expert or frozen parameters: {counts}, frozen={frozen}")
    policy.get_optim_params = lambda: (param for param in policy.parameters() if param.requires_grad)
    print(f"Action-expert-only parameters: trainable={sum(counts.values()):,}, frozen={frozen:,}; groups={counts}", flush=True)


def _configure_full_runtime(args, helper):
    from lerobot.configs.train import CheckpointFormat

    def full_policy_config(a, manifest, apis):
        cfg, model, tokenizer = pi05.policy_config(a, manifest, apis)
        cfg.use_peft = False
        cfg.freeze_vision_encoder = a.action_expert_only
        cfg.train_expert_only = a.action_expert_only
        cfg.gradient_checkpointing = True
        cfg.optimizer_lr = a.lr
        cfg.scheduler_decay_lr = a.decay_lr
        cfg.scheduler_warmup_steps = (
            a.warmup_steps if a.warmup_steps is not None else min(500, max(1, a.steps // 10))
        )
        cfg.scheduler_decay_steps = a.decay_steps if a.decay_steps is not None else a.steps
        # In distributed runs, each rank binds to its own local device via Accelerate.
        if not a.check_only and int(os.environ.get("WORLD_SIZE", "1")) > 1:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            cfg.device = f"cuda:{local_rank}"
        return cfg, model, tokenizer

    base._policy_config = full_policy_config
    def configured_strict_policy(ctx):
        policy = pi05.strict_pi05(ctx)
        if args.action_expert_only:
            _check_action_expert_policy(policy)
        return policy

    base.strict_policy = configured_strict_policy

    if args.action_expert_only and args.decay_steps is not None and args.decay_steps > args.steps:
        original_import_native = base._import_native_train

        def import_native_with_full_schedule():
            native = original_import_native()
            original_make_optimizer = native.make_optimizer_and_scheduler

            def make_optimizer_with_full_schedule(cfg, policy):
                # LeRobot scales the cosine schedule to the run length by default.
                # Keep the configured schedule when running only its initial segment.
                scheduler_cfg = copy(cfg)
                scheduler_cfg.steps = args.decay_steps
                return original_make_optimizer(scheduler_cfg, policy)

            native.make_optimizer_and_scheduler = make_optimizer_with_full_schedule
            return native

        base._import_native_train = import_native_with_full_schedule
    base._load_release_helper = lambda root: helper

    # Allow multi-GPU world_size > 1 (single_gpu_uuid check is replaced cleanly).
    base.require_single_gpu_uuid = lambda value=None: _validate_multi_gpu_uuids(args.target_gpus)

    orig_prepare = base.prepare

    def configured_prepare(a, **kwargs):
        import torch

        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        saved_frac = os.environ.pop("B601_GPU_MEMORY_FRACTION", None)
        if not a.check_only and world_size > 1:
            torch.cuda.set_device(local_rank)
            if saved_frac is not None:
                fraction = float(saved_frac)
                if not math.isfinite(fraction) or not 0 < fraction <= 1:
                    raise ValueError("GPU memory fraction must be finite and in (0,1]")
                torch.cuda.set_per_process_memory_fraction(fraction, device=local_rank)
        try:
            if a.check_only or world_size <= 1:
                if saved_frac is not None:
                    os.environ["B601_GPU_MEMORY_FRACTION"] = saved_frac
            ctx = orig_prepare(a, **kwargs)
        finally:
            if saved_frac is not None:
                os.environ["B601_GPU_MEMORY_FRACTION"] = saved_frac
        ctx.cfg.peft = None
        ctx.cfg.policy.use_peft = False
        ctx.cfg.num_workers = a.num_workers
        ctx.cfg.persistent_workers = a.num_workers > 0
        ctx.cfg.accelerator.gradient_accumulation.steps = a.grad_accum
        if not a.check_only and a.target_gpus > 1:
            ctx.cfg.parallelism.dp_replicate = 1
            ctx.cfg.parallelism.dp_shard = a.target_gpus
            ctx.cfg.accelerator.fsdp.wrap_modules = list(DEFAULT_FSDP_WRAP_MODULES)
            ctx.cfg.accelerator.fsdp.reshard_after_forward = False
            ctx.cfg.checkpoint_format = CheckpointFormat.SAFETENSORS_DCP
        ctx.cfg.validate()
        return ctx

    base.prepare = configured_prepare

    orig_build_hooks = base.build_hooks

    def full_hooks(native, ctx):
        hooks = orig_build_hooks(native, ctx)
        orig_make_loaders = native.make_dataloaders

        def distributed_loaders(cfg, dataset, eval_dataset, step, parallel_dims):
            # Wrap rows cleanly (MODEL_KEYS + task + pad) and let Accelerate iterate. The
            # *training order* must come from ctx.sampler: the manifest task/source weights live
            # only there. The native EpisodeAwareSampler is uniform over frames, which silently
            # collapsed 1:1:1 into raw frame proportions (identical md5 / identical loss curves
            # for both groups). The eval loader stays on the native path so both groups share
            # the exact same eval frame set.
            train_wrapped = base._ModelRows(dataset)
            train_wrapped.meta = dataset.meta
            train_wrapped.episodes = dataset.episodes
            train_wrapped.num_frames = dataset.num_frames
            train_wrapped.absolute_to_relative_idx = getattr(dataset, "absolute_to_relative_idx", None)

            eval_wrapped = None
            if eval_dataset is not None:
                eval_wrapped = base._ModelRows(eval_dataset)
                eval_wrapped.meta = eval_dataset.meta
                eval_wrapped.episodes = eval_dataset.episodes
                eval_wrapped.num_frames = eval_dataset.num_frames
                eval_wrapped.hf_dataset = eval_dataset.hf_dataset
                eval_wrapped.absolute_to_relative_idx = getattr(eval_dataset, "absolute_to_relative_idx", None)

            previous_cap = cfg.max_eval_samples
            original_class = ctx.apis.torch.utils.data.DataLoader
            default_collate = ctx.apis.torch.utils.data.default_collate
            debug_mix = os.environ.get("B601_DEBUG_TASK_MIX", "") == "1"
            mix_counts: dict = {}
            batch_count = [0]

            def dataloader(data, *args, **kwargs):
                if data is train_wrapped:
                    sl = kwargs.get("sampler")
                    if sl is not None and sl is not ctx.sampler:
                        print(
                            f"[sampler] train loader: replacing native {type(sl).__name__} with "
                            f"manifest-weighted {type(ctx.sampler).__name__} "
                            f"(num_samples={len(ctx.sampler)})",
                            flush=True,
                        )
                    kwargs.update(sampler=ctx.sampler, shuffle=False)
                    if debug_mix:
                        inner_collate = kwargs.get("collate_fn") or default_collate
                        workers = kwargs.get("num_workers") or 0

                        def counting_collate(batch):
                            out = inner_collate(batch)
                            tasks = out.get("task") if isinstance(out, dict) else None
                            if tasks is not None:
                                if isinstance(tasks, str):
                                    tasks = [tasks]
                                for item in tasks:
                                    mix_counts[item] = mix_counts.get(item, 0) + 1
                                batch_count[0] += 1
                                if batch_count[0] % 5 == 0:
                                    total = sum(mix_counts.values())
                                    ordered = {str(k): round(v / total, 4) for k, v in mix_counts.items()}
                                    print(
                                        f"[mix] batches={batch_count[0]} frames={total} share={ordered}",
                                        flush=True,
                                    )
                            return out

                        kwargs["collate_fn"] = counting_collate
                        if workers > 0:
                            print(
                                f"[mix] WARNING num_workers={workers}>0: collate runs inside worker "
                                f"processes, per-process counts stay partial",
                                flush=True,
                            )
                return original_class(data, *args, **kwargs)

            try:
                cfg.max_eval_samples = len(ctx.val_indices)
                ctx.apis.torch.utils.data.DataLoader = dataloader
                return orig_make_loaders(cfg, train_wrapped, eval_wrapped, step, parallel_dims)
            finally:
                ctx.apis.torch.utils.data.DataLoader = original_class
                cfg.max_eval_samples = previous_cap

        hooks["make_dataloaders"] = distributed_loaders
        return hooks

    base.build_hooks = full_hooks


def _write_selection_report(args, manifest: dict) -> Path:
    out_dir = args.project_root / "reports/real_pi05_full"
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
        "fine_tuning_mode": "action_expert_only" if args.action_expert_only else "full_vlm_and_action_expert",
        "use_peft": False,
        "freeze_vision_encoder": args.action_expert_only,
        "train_expert_only": args.action_expert_only,
        "gradient_checkpointing": True,
        "fsdp_wrap_modules": list(DEFAULT_FSDP_WRAP_MODULES),
        "estimated_vram_gb": args.estimated_vram_gb,
        "target_gpus": args.target_gpus,
        "micro_batch_per_gpu": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_global_batch": args.batch_size * args.target_gpus * args.grad_accum,
        "lr": args.lr,
        "decay_lr": args.decay_lr,
        "warmup_steps": args.warmup_steps,
        "decay_steps": args.decay_steps,
        "step_limit": args.steps,
    }
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def main(argv=None) -> int:
    args = parse_full_args(argv)
    real_lora._patch_base_for_real(args.release_root)

    helper = base._load_release_helper(args.release_root)
    manifest = helper.read_release_config(args.release_root)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        _write_selection_report(args, manifest)

    _configure_full_runtime(args, helper)
    original_parse = base.parse_args
    original_check_context = base.check_context

    def full_check_context(ctx):
        checked = original_check_context(ctx)
        checked["policy_loader_plan"].update(
            {
                "input_image_shapes": {
                    key: list(ctx.cfg.policy.input_features[key].shape) for key in REAL_MODEL_KEYS[2:]
                },
                "policy_image_resolution": list(getattr(ctx.cfg.policy, "image_resolution", (224, 224))),
                "fine_tuning_mode": "action_expert_only" if args.action_expert_only else "full_vlm_and_action_expert",
                "use_peft": False,
                "freeze_vision_encoder": args.action_expert_only,
                "train_expert_only": args.action_expert_only,
                "estimated_vram_gb": args.estimated_vram_gb,
                "target_gpus": args.target_gpus,
                "fsdp_wrap_modules": list(DEFAULT_FSDP_WRAP_MODULES),
            }
        )
        return checked

    base.parse_args = lambda _argv=None: args
    base.check_context = full_check_context
    try:
        return base.main(argv)
    finally:
        base.parse_args = original_parse
        base.check_context = original_check_context


if __name__ == "__main__":
    raise SystemExit(main())

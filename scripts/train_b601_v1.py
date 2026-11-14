"""Local/offline, source-weighted SmolVLA adapter for the pinned native train loop.

The coordinating agent must launch actual training through gpu_guard.py. This
entry point never selects a GPU and never falls back to CPU training. Check-only
loads data/configuration on CPU; it does not construct a policy or an optimizer.

For an independent CPU model check:
  args = parse_args([... , '--check-only'])
  ctx = prepare(args)
  policy = ctx.model_loader()                 # explicit strict CPU model load
  preprocessor, postprocessor = ctx.processor_factory()

Native training still owns optimizer/AMP/evaluation/checkpoint/processor saving.
Four temporary, restored hooks replace only data selection, loaders, strict
policy loading and processors. Resume restores native model/optimizer/scheduler
state but not the exact weighted-sampler cursor. Multi-GPU is unsupported.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from enum import Enum
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace

MAX_STEPS = 100_000
SEED = 42
ACTION_HORIZON = 50
VAL_FRAMES_PER_SOURCE = 20
MODEL_KEYS = ("observation.state", "action", "observation.images.external", "observation.images.wrist")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--release-root", type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-freq", type=int, default=100)
    parser.add_argument("--save-freq", type=int, default=100)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args(argv)
    for name in ("steps", "batch_size", "eval_freq", "save_freq"):
        if type(getattr(args, name)) is not int or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be a positive integer")
    if args.steps > MAX_STEPS:
        parser.error(f"--steps cannot exceed {MAX_STEPS}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.run_name):
        parser.error("--run-name must be a simple identifier, not a path")
    args.project_root = args.project_root.resolve()
    args.release_root = (args.release_root or args.project_root / "datasets/b601_dataset_v1").resolve()
    return args


def require_single_gpu_uuid(value=None):
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "") if value is None else value
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value):
        raise ValueError("Training requires exactly one full GPU UUID in CUDA_VISIBLE_DEVICES, supplied by the coordinating gpu_guard launcher")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("This weighted training entry point supports one process/GPU only")
    return value


def _offline_runtime(project, check_only):
    os.environ.setdefault("HF_HOME", str(project / "cache/huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(project / "cache/datasets"))
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled", WANDB_DISABLED="true")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "2")
    if check_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _load_apis():
    # Deliberately do not import modeling_smolvla or lerobot_train in check-only.
    import draccus
    import torch
    from lerobot.configs.default import DatasetConfig, TrackioConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.factory import make_pre_post_processors

    torch.set_num_threads(2)
    return SimpleNamespace(
        torch=torch, TrainPipelineConfig=TrainPipelineConfig, DatasetConfig=DatasetConfig,
        TrackioConfig=TrackioConfig, policy_class=None,
        decode_smol_config=lambda raw: draccus.decode(SmolVLAConfig, raw),
        make_pre_post_processors=make_pre_post_processors,
    )


def _load_release_helper(release):
    path = release / "training/release_dataset.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("b601_v1_release_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _shape(feature):
    return tuple(feature["shape"] if isinstance(feature, dict) else feature.shape)


def _policy_config(args, manifest, apis):
    base = args.project_root / "models/SmolVLA-base"
    vlm = args.project_root / "models/SmolVLM2-500M-Video-Instruct"
    for path in (base / "config.json", base / "model.safetensors", vlm / "config.json",
                 vlm / "tokenizer_config.json", vlm / "tokenizer.json"):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required complete local model asset: {path}")
    if not any((vlm / name).is_file() for name in ("preprocessor_config.json", "processor_config.json")):
        raise FileNotFoundError("Local VLM processor configuration is missing")
    raw = _read_json(base / "config.json")
    if raw.pop("type", None) != "smolvla":
        raise ValueError("Local base configuration must declare type=smolvla")
    features = manifest["info"]["features"]
    if _shape(features["observation.state"]) != (7,) or _shape(features["action"]) != (7,):
        raise ValueError("Release state and action must each have exactly seven motor-angle dimensions")
    inputs = {"observation.state": {"type": "STATE", "shape": [7]}}
    for key in MODEL_KEYS[2:]:
        shape = _shape(features[key])
        if len(shape) != 3 or shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB metadata for {key}")
        inputs[key] = {"type": "VISUAL", "shape": [3, shape[0], shape[1]]}
    # Preserve the entire base architecture (prefix length, expert layers,
    # language padding, 32-wide projections, etc.); replace only task interfaces.
    raw.update(device="cpu" if args.check_only else "cuda", pretrained_path=str(base),
               input_features=inputs, output_features={"action": {"type": "ACTION", "shape": [7]}},
               vlm_model_name=str(vlm), load_vlm_weights=False, empty_cameras=0,
               compile_model=False, push_to_hub=False, use_peft=False,
               adapt_to_pi_aloha=False, use_delta_joint_actions_aloha=False,
               chunk_size=ACTION_HORIZON, n_action_steps=ACTION_HORIZON, n_obs_steps=1)
    config = apis.decode_smol_config(raw)
    if config.device != ("cpu" if args.check_only else "cuda"):
        raise RuntimeError("Requested training device was unavailable; automatic CPU training is forbidden")
    if config.max_state_dim < 7 or config.max_action_dim < 7:
        raise ValueError("Base padded dimensions cannot represent seven-dimensional motor angles")
    return config, base, vlm


def _balanced_validation_indices(rows, tasks):
    rng = random.Random(SEED)
    frames = defaultdict(list)
    for index, task_index in enumerate(rows["task_index"]):
        frames[int(task_index)].append(index)
    groups = defaultdict(list)
    for task in tasks:
        groups[task["source_id"]].append(task)
    selected = []
    task_counts = {}
    replacement = False
    for source in sorted(groups):
        source_tasks = sorted(groups[source], key=lambda item: item["task_index"])
        if len(source_tasks) > VAL_FRAMES_PER_SOURCE:
            raise ValueError("Validation quota cannot cover every declared task in this source")
        for offset, task in enumerate(source_tasks):
            candidates = frames[task["task_index"]]
            if not candidates:
                raise ValueError(f"Validation split has no frames for task_id={task['task_id']}")
            quota = VAL_FRAMES_PER_SOURCE // len(source_tasks) + (offset < VAL_FRAMES_PER_SOURCE % len(source_tasks))
            if len(candidates) >= quota:
                chosen = rng.sample(candidates, quota)
            else:
                chosen = rng.choices(candidates, k=quota)
                replacement = True
            selected.extend(chosen)
            task_counts[str(task["task_id"])] = quota
    source_counts = Counter(str(tasks_by_index(tasks)[int(rows["task_index"][index])]["source_id"]) for index in selected)
    return tuple(selected), {"seed": SEED, "frames_per_source": VAL_FRAMES_PER_SOURCE,
                             "source_frame_counts": dict(source_counts), "task_frame_counts": task_counts,
                             "sample_count": len(selected), "replacement_for_short_tasks": replacement}


def tasks_by_index(tasks):
    return {item["task_index"]: item for item in tasks}


def prepare(args, *, apis=None, helper=None):
    """Prepare CPU data/config and expose explicit model/processor factories.

    Return fields: cfg, train, val, sampler, val_indices, validation_plan,
    model_loader(), processor_factory(). Only explicitly calling model_loader
    constructs a model. Use args.check_only=True for a coordinator's CPU check.
    """
    if not args.check_only:
        require_single_gpu_uuid()
    _offline_runtime(args.project_root, args.check_only)
    apis = _load_apis() if apis is None else apis
    if not args.check_only and "B601_GPU_MEMORY_FRACTION" in os.environ:
        fraction = float(os.environ["B601_GPU_MEMORY_FRACTION"])
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("GPU memory fraction must be finite and in (0,1]")
        apis.torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    helper = _load_release_helper(args.release_root) if helper is None else helper
    manifest = helper.read_release_config(args.release_root)
    policy_config, base, vlm = _policy_config(args, manifest, apis)
    delta = {"action": [i / 30 for i in range(ACTION_HORIZON)]}
    train, sampler = helper.load_training_dataset(args.release_root, delta_timestamps=delta)
    val_episodes = manifest["splits"]["val_episode_indices"]
    val = helper._new_official_dataset(root=args.release_root / "dataset", episodes=list(val_episodes),
                                       video_backend="pyav", delta_timestamps=delta)
    train_rows = helper.validate_row_identifiers(train.hf_dataset, manifest["tasks"])
    val_rows = helper.validate_row_identifiers(val.hf_dataset, manifest["tasks"])
    expected_train = set(manifest["splits"]["train_episode_indices"])
    if set(train_rows["episode_index"]) != expected_train or set(val_rows["episode_index"]) != set(val_episodes):
        raise ValueError("Reader episode selection disagrees with the fixed split manifest")
    if expected_train & set(val_episodes):
        raise ValueError("Train and validation episodes overlap")
    val.meta.stats = train.meta.stats
    val_indices, validation_plan = _balanced_validation_indices(val_rows, manifest["tasks"])
    dataset_config = apis.DatasetConfig(
        repo_id="local/b601_dataset_v1", root=str(args.release_root / "dataset"),
        episodes=sorted(expected_train), streaming=False, video_backend="pyav", use_imagenet_stats=False,
        # A positive marker satisfies native validation. The hooked dataset
        # factory never uses this number to repartition the frozen manifest.
        eval_split=len(val_episodes) / manifest["info"]["total_episodes"],
    )
    cfg = apis.TrainPipelineConfig(
        dataset=dataset_config, policy=policy_config, output_dir=args.project_root / "outputs/train" / args.run_name,
        job_name=args.run_name, steps=args.steps, batch_size=args.batch_size, seed=SEED,
        num_workers=0, persistent_workers=False, log_freq=min(10, args.steps),
        eval_steps=args.eval_freq, max_eval_samples=len(val_indices), env_eval_freq=0,
        save_freq=args.save_freq, save_checkpoint=True, save_checkpoint_to_hub=False,
        trackio=apis.TrackioConfig(enable=False), resume=False, use_policy_training_preset=True,
    )
    cfg.accelerator.mixed_precision = "no" if args.check_only else "bf16"
    cfg.accelerator.gradient_accumulation.steps = 1
    cfg.validate()
    ctx = SimpleNamespace(args=args, apis=apis, helper=helper, manifest=manifest, cfg=cfg,
                          train=train, val=val, sampler=sampler, base_model=base, vlm_model=vlm,
                          train_rows=train_rows, val_rows=val_rows, val_indices=val_indices,
                          validation_plan=validation_plan)
    ctx.model_loader = lambda: strict_policy(ctx)
    ctx.processor_factory = lambda: fresh_processors(ctx)
    return ctx


def _policy_class(ctx):
    if ctx.apis.policy_class is not None:
        return ctx.apis.policy_class
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    return SmolVLAPolicy


def strict_policy(ctx):
    policy = _policy_class(ctx).from_pretrained(
        str(ctx.cfg.checkpoint_path / 'pretrained_model' if ctx.cfg.resume else ctx.base_model),
        config=ctx.cfg.policy, strict=True, local_files_only=True, token=False,
    )
    policy.to(ctx.cfg.policy.device)
    return policy


def fresh_processors(ctx):
    return ctx.apis.make_pre_post_processors(
        policy_cfg=ctx.cfg.policy, pretrained_path=None, dataset_stats=ctx.train.meta.stats,
    )


class _ModelRows:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[index]
        return {key: row[key] for key in (*MODEL_KEYS, "task", "action_is_pad") if key in row}


def build_hooks(native, ctx):
    original_loaders = native.make_dataloaders

    def datasets_factory(cfg):
        if cfg is not ctx.cfg:
            raise ValueError("Unexpected native training config")
        return ctx.train, ctx.val

    def loader_factory(cfg, dataset, eval_dataset, step, parallel_dims):
        expected_step = getattr(ctx, 'resume_step', 0)
        if dataset is not ctx.train or eval_dataset is not ctx.val or step != expected_step:
            raise ValueError("Unexpected dataset or restored training step")
        if getattr(parallel_dims, "dp_world_size", 1) != 1:
            raise ValueError("Weighted sampler supports a single data-parallel worker")
        original_class = ctx.apis.torch.utils.data.DataLoader

        def dataloader(data, *args, **kwargs):
            if data is ctx.train:
                kwargs.update(sampler=ctx.sampler, shuffle=False)
                data = _ModelRows(data)
            elif data is ctx.val:
                kwargs.update(sampler=ctx.val_indices, shuffle=False)
                # Avoid extra bias from a smaller last eval batch while keeping
                # the native policy's masked action-loss aggregation unchanged.
                kwargs["batch_size"] = math.gcd(kwargs.get("batch_size", cfg.batch_size), len(ctx.val_indices))
                data = _ModelRows(data)
            return original_class(data, *args, **kwargs)

        previous_cap = cfg.max_eval_samples
        try:
            # Bypass the native per-task cap: our manifest-backed fixed source
            # quota is already selected in filtered validation-row coordinates.
            cfg.max_eval_samples = 0
            ctx.apis.torch.utils.data.DataLoader = dataloader
            return original_loaders(cfg, dataset, eval_dataset, step, parallel_dims)
        finally:
            ctx.apis.torch.utils.data.DataLoader = original_class
            cfg.max_eval_samples = previous_cap

    def policy_factory(cfg, ds_meta=None, env_cfg=None, rename_map=None, defer_weight_load=False, pretrained_path=None):
        expected_path = ctx.cfg.checkpoint_path / 'pretrained_model' if ctx.cfg.resume else None
        if cfg is not ctx.cfg.policy or ds_meta is not ctx.train.meta or env_cfg or rename_map or defer_weight_load or pretrained_path != expected_path:
            raise ValueError("Unexpected policy factory options for strict local training")
        return strict_policy(ctx)

    def processor_factory(policy_cfg, pretrained_path=None, pretrained_revision=None, **kwargs):
        if policy_cfg is not ctx.cfg.policy:
            raise ValueError("Unexpected processor policy configuration")
        if ctx.cfg.resume:
            return ctx.apis.make_pre_post_processors(policy_cfg=policy_cfg,
                pretrained_path=str(ctx.cfg.checkpoint_path / 'pretrained_model'),
                pretrained_revision=pretrained_revision, **kwargs)
        return fresh_processors(ctx)

    return {"make_train_eval_datasets": datasets_factory, "make_dataloaders": loader_factory,
            "make_policy": policy_factory, "make_pre_post_processors": processor_factory}


@contextmanager
def install_training_hooks(native, ctx):
    hooks = build_hooks(native, ctx)
    if ctx.cfg.resume:
        restore = native.resume_after_prepare

        def verified_restore(cfg, accelerator, policy, optimizer, scheduler, ema=None):
            restore(cfg, accelerator, policy, optimizer, scheduler, ema)
            optimizer_steps = {int(v['step'].item()) for v in optimizer.state.values() if 'step' in v}
            raw_scheduler = getattr(scheduler, 'scheduler', scheduler)
            if optimizer_steps != {ctx.resume_step} or raw_scheduler.last_epoch != ctx.resume_step:
                raise ValueError('Restored optimizer/scheduler step differs from checkpoint')
            print(json.dumps({'resume_state_verified': True, 'step': ctx.resume_step,
                'optimizer_steps': sorted(optimizer_steps), 'scheduler_last_epoch': raw_scheduler.last_epoch,
                'learning_rates': [g['lr'] for g in optimizer.param_groups]}), flush=True)

        hooks['resume_after_prepare'] = verified_restore
    originals = {key: getattr(native, key) for key in hooks}
    try:
        for key, value in hooks.items():
            setattr(native, key, value)
        yield
    finally:
        for key, value in originals.items():
            setattr(native, key, value)


def _numeric_take(dataset, key, indices):
    import numpy as np
    table = dataset.hf_dataset
    if callable(getattr(table, "select_columns", None)):
        return np.asarray(table.select_columns([key]).with_format("numpy")[list(indices)][key])
    return np.asarray(table[key])[list(indices)]


def check_context(ctx):
    """CPU data/statistics/temporal checks; never invokes a model factory."""
    import numpy as np
    for key in ("action", "observation.state"):
        for statistic in ("mean", "std"):
            value = np.asarray(ctx.train.meta.stats[key][statistic])
            if value.shape != (7,) or not np.isfinite(value).all():
                raise ValueError(f"Training-only {key}/{statistic} must be a finite seven-vector")
    weights = ctx.sampler.weights
    if hasattr(weights, "detach"):
        weights = weights.detach().cpu().numpy()
    weights = np.asarray(weights, dtype=np.float64)
    if len(weights) != len(ctx.train) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Training sampler has invalid per-frame weights")
    weights = weights / weights.sum()
    sources = np.asarray(ctx.train_rows["source_id"])
    mass = {str(source): float(weights[sources == source].sum()) for source in sorted(set(sources.tolist()))}
    configured = ctx.manifest["sampling"].get("source_weights") or {key: 1 for key in mass}
    expected = {str(key): float(value) for key, value in configured.items()}
    total = sum(expected.values())
    if any(abs(mass[key] - expected[key] / total) > 1e-10 for key in mass):
        raise ValueError("Training sampler source mass disagrees with the configured source weights")
    episodes = [int(value) for value in ctx.train_rows["episode_index"]]
    first_end = next((i - 1 for i, episode in enumerate(episodes) if episode != episodes[0]), len(episodes) - 1)
    checks = []
    for index in sorted({0, first_end, len(episodes) - 1}):
        end = index
        while end + 1 < len(episodes) and episodes[end + 1] == episodes[index]:
            end += 1
        positions = np.arange(index, index + ACTION_HORIZON)
        sample = ctx.train[index]
        action = np.asarray(sample["action"])
        mask = np.asarray(sample["action_is_pad"])
        np.testing.assert_allclose(action, _numeric_take(ctx.train, "action", np.minimum(positions, end)), rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(mask, positions > end)
        np.testing.assert_allclose(np.asarray(sample["observation.state"]), _numeric_take(ctx.train, "observation.state", [index])[0])
        if action.shape != (ACTION_HORIZON, 7) or mask.shape != (ACTION_HORIZON,):
            raise ValueError("Action chunk or episode-padding mask has an unexpected shape")
        task = tasks_by_index(ctx.manifest["tasks"])[int(ctx.train_rows["task_index"][index])]
        if sample["task"] != task["task"]:
            raise ValueError("Reader task text differs from the author's fixed manifest instruction")
        for key in MODEL_KEYS[2:]:
            image = np.asarray(sample[key])
            if tuple(image.shape) != _shape(ctx.cfg.policy.input_features[key]) or not np.isfinite(image).all():
                raise ValueError(f"Invalid actual camera sample for {key}")
        checks.append({"train_row": index, "episode_index": episodes[index], "padded_steps": int(mask.sum())})
    return {"state_dim": 7, "action_dim": 7, "camera_keys": list(MODEL_KEYS[2:]),
            "train_frames": len(ctx.train), "val_frames": len(ctx.val),
            "source_probability_mass": mass, "validation_selection": ctx.validation_plan,
            "shift": {"passed": True, "delta_timestamps": [i / 30 for i in range(ACTION_HORIZON)], "boundary_checks": checks, "labels_changed": False},
            "policy_loader_plan": {"base_model": str(ctx.base_model), "strict": True, "local_files_only": True,
                                   "vlm_model_name": str(ctx.vlm_model), "load_vlm_weights": False},
            "large_model_constructed": False, "optimizer_updates": 0}


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, SimpleNamespace):
        return _jsonable(vars(value))
    return value


def _write_plan(ctx, checked):
    directory = ctx.args.project_root / "reports/training_plans"
    directory.mkdir(parents=True, exist_ok=True)
    native_config = directory / f"{ctx.args.run_name}.train_config.json"
    native_config.write_text(json.dumps(_jsonable(ctx.cfg.to_dict()), indent=2), encoding="utf-8")
    plan = {"status": "cpu_check_passed", "check_only": ctx.args.check_only,
            "project_root": str(ctx.args.project_root), "release_root": str(ctx.args.release_root),
            "native_config_json": str(native_config), "native_eval_split_is_manifest_marker_only": True,
            "steps_cap": MAX_STEPS, "resume_supported": True,
            "resume_checkpoint": str(ctx.cfg.checkpoint_path) if ctx.cfg.resume else None,
            "resume_step": getattr(ctx, 'resume_step', 0), "sample_exact_resume": False,
            "multi_gpu_supported": False,
            "training_launch_requirement": "Coordinating gpu_guard launcher; UUID validation is not a GPU reservation",
            "checks": checked}
    path = directory / f"{ctx.args.run_name}.plan.json"
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return path


def _import_native_train():
    from lerobot.scripts import lerobot_train
    return lerobot_train


def configure_resume(ctx):
    """Restore native config/state; retain fixed data and weighted sampling distribution.

    Weighted sampler uses its own seeded generator and restarts its draw sequence,
    retaining the distribution but repeating the old prefix rather than restoring
    an exact cursor. Native resume restores optimizer, scheduler and global RNG.
    """
    import draccus
    checkpoint = ctx.args.resume_checkpoint.resolve()
    allowed = (ctx.args.project_root / 'outputs/train').resolve()
    if not checkpoint.is_relative_to(allowed):
        raise ValueError('Resume checkpoint must be inside this project outputs/train')
    for relative in ('pretrained_model/model.safetensors', 'pretrained_model/train_config.json',
                     'pretrained_model/policy_preprocessor.json', 'pretrained_model/policy_postprocessor.json',
                     'training_state/training_step.json', 'training_state/optimizer_state.safetensors',
                     'training_state/scheduler_state.json', 'training_state/rng_state.safetensors'):
        if not (checkpoint / relative).is_file():
            raise FileNotFoundError(checkpoint / relative)
    metadata = _read_json(checkpoint / 'training_state/training_step.json')
    if metadata['batch_size'] != ctx.args.batch_size or metadata['dp_world_size'] != 1:
        raise ValueError('Resume must preserve saved batch size and single-GPU topology')
    if not 0 < metadata['step'] < ctx.args.steps:
        raise ValueError('Resume step must be positive and below total requested steps')
    cfg = draccus.decode(ctx.apis.TrainPipelineConfig,
                         _read_json(checkpoint / 'pretrained_model/train_config.json'))
    if cfg.checkpoint_format.value != 'safetensors':
        raise ValueError('Only the existing unsharded safetensors checkpoint is supported')
    for key, feature in ctx.cfg.policy.input_features.items():
        if key not in cfg.policy.input_features or _shape(cfg.policy.input_features[key]) != _shape(feature):
            raise ValueError('Checkpoint camera/state interface differs from current release')
    if _shape(cfg.policy.output_features['action']) != (7,) or cfg.steps != ctx.args.steps:
        raise ValueError('Resume requires seven actions and unchanged scheduler training budget')
    if cfg.dataset.root != str(ctx.args.release_root / 'dataset') or cfg.dataset.episodes != ctx.cfg.dataset.episodes:
        raise ValueError('Checkpoint data selection differs from current fixed training split')
    cfg.output_dir = ctx.cfg.output_dir
    cfg.job_name = ctx.args.run_name
    cfg.resume = True
    cfg.checkpoint_path = checkpoint
    cfg.policy.device = 'cpu' if ctx.args.check_only else 'cuda'
    ctx.cfg = cfg
    ctx.resume_step = metadata['step']
    print(json.dumps({'resume_checkpoint': str(checkpoint), 'restored_step': ctx.resume_step,
                      'total_steps': cfg.steps, 'sample_exact_resume': False}), flush=True)


def main(argv=None):
    args = parse_args(argv)
    ctx = prepare(args)
    if args.resume_checkpoint is not None:
        configure_resume(ctx)
    checked = check_context(ctx)
    path = _write_plan(ctx, checked)
    print(json.dumps({"status": "cpu_check_passed", "check_only": args.check_only, "plan": str(path)}, indent=2), flush=True)
    if args.check_only:
        return 0
    native = _import_native_train()
    saved_argv = sys.argv
    try:
        if ctx.cfg.resume:
            # Native validate resolves checkpoint_path from this CLI field again.
            sys.argv = [saved_argv[0], '--config_path=' + str(ctx.cfg.checkpoint_path / 'pretrained_model/train_config.json')]
        with install_training_hooks(native, ctx):
            native.train(ctx.cfg)
    finally:
        sys.argv = saved_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

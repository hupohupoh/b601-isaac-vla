"""One offline GR00T prediction on its native DROID contract, under gpu_guard."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


COSMOS_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"
DEFAULT_TAG = "oxe_droid_relative_eef_relative_joint"
SHARD_BYTES = {"model-00001-of-00002.safetensors": 4990519232,
               "model-00002-of-00002.safetensors": 1919980184}
COSMOS_WEIGHT_BYTES = 4877470304


def validate_backbone_files(backbone):
    weight = backbone / "model.safetensors"
    if not weight.is_file() or weight.stat().st_size != COSMOS_WEIGHT_BYTES:
        raise ValueError(f"Local Cosmos model is incomplete: expected {COSMOS_WEIGHT_BYTES} weight bytes")
    if not (backbone / "config.json").is_file():
        raise ValueError("Local Cosmos config.json is missing")


def validate_native_action_widths(actions, dimensions):
    if set(actions) != set(dimensions):
        raise ValueError("Native action keys differ from checkpoint modalities")
    for key, width in dimensions.items():
        if actions[key].shape[-1] != width:
            raise ValueError(f"Native action width differs for {key}: expected {width}")


def inspect_checkpoint(model, tag):
    config = json.loads((model / "config.json").read_text(encoding="utf-8-sig"))
    processor = json.loads((model / "processor_config.json").read_text(encoding="utf-8-sig"))
    statistics = json.loads((model / "statistics.json").read_text(encoding="utf-8-sig"))
    modalities = processor["processor_kwargs"]["modality_configs"]
    if tag not in modalities or tag not in statistics:
        raise ValueError(f"Embodiment {tag!r} is not supported by this checkpoint; no statistics will be manufactured")
    modality = modalities[tag]
    stats = statistics[tag]
    dimensions = {}
    action_dimensions = {}
    for kind, result in [("state", dimensions), ("action", action_dimensions)]:
        for key in modality[kind]["modality_keys"]:
            values = stats[kind][key]["mean"]
            if not values or not all(isinstance(v, (float, int)) for v in values):
                raise ValueError(f"Invalid checkpoint {kind} statistics for {key}")
            result[key] = len(values)
    if len(modality["action"]["delta_indices"]) != config["action_horizon"]:
        raise ValueError("Action horizon differs between checkpoint and processor")
    hashes = {name: hashlib.sha256((model / name).read_bytes()).hexdigest()
              for name in ["config.json", "processor_config.json", "statistics.json"]}
    return modality, stats, {
        "embodiment_tag": tag, "state_dimensions": dimensions,
        "action_dimensions": action_dimensions,
        "native_state_dim": sum(dimensions.values()),
        "native_action_dim": sum(action_dimensions.values()),
        "video_keys": modality["video"]["modality_keys"],
        "video_history_frames": len(modality["video"]["delta_indices"]),
        "action_horizon": config["action_horizon"],
        "original_metadata_sha256": hashes,
    }


def redirect_runtime_metadata(config, processor, alias):
    config = copy.deepcopy(config)
    processor = copy.deepcopy(processor)
    config["model_name"] = str(alias)
    processor["processor_kwargs"]["model_name"] = str(alias)
    return config, processor


def prepare_runtime_view(root, model, backbone):
    """Redirect only the two official model-name parameters to a local alias."""
    backbone = backbone.resolve()
    backbone.relative_to((root / "models").resolve())
    validate_backbone_files(backbone)
    runtime_root = root / "models" / "groot-runtime"
    alias = runtime_root / "nvidia" / "Cosmos-Reason2-2B"
    alias.parent.mkdir(parents=True, exist_ok=True)
    if alias.exists() or alias.is_symlink():
        if alias.resolve() != backbone:
            raise ValueError("Runtime Cosmos alias already points to another directory")
    else:
        alias.symlink_to(backbone, target_is_directory=True)
    view = runtime_root / "GR00T-N1.7-3B"
    view.mkdir(parents=True, exist_ok=True)
    original_config = json.loads((model / "config.json").read_text(encoding="utf-8-sig"))
    original_processor = json.loads((model / "processor_config.json").read_text(encoding="utf-8-sig"))
    config, processor = redirect_runtime_metadata(original_config, original_processor, alias)
    hashes = {}
    for name, payload in [("config.json", config), ("processor_config.json", processor)]:
        destination = view / name
        if destination.exists():
            if json.loads(destination.read_text()) != payload:
                raise ValueError(f"Existing runtime metadata differs: {name}")
        else:
            destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        hashes[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    links = {}
    for name in [*SHARD_BYTES, "model.safetensors.index.json", "statistics.json", "embodiment_id.json"]:
        original = (model / name).resolve()
        if not original.is_file():
            raise ValueError(f"Missing original checkpoint file: {name}")
        destination = view / name
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != original:
                raise ValueError(f"Runtime link differs from original: {name}")
        else:
            destination.symlink_to(original)
        links[name] = str(destination.resolve())
    return {
        "cosmos_revision": COSMOS_REVISION, "cosmos_local_alias": str(alias),
        "cosmos_resolved_directory": str(alias.resolve()),
        "cosmos_weight_bytes": COSMOS_WEIGHT_BYTES,
        "original_checkpoint_metadata_modified": False,
        "runtime_model_directory": str(view), "runtime_metadata_sha256": hashes,
        "original_weights_statistics_links": links,
        "metadata_differences": [
            {"file": "config.json", "path": "model_name", "before": original_config.get("model_name"), "after": str(alias)},
            {"file": "processor_config.json", "path": "processor_kwargs.model_name", "before": original_processor["processor_kwargs"].get("model_name"), "after": str(alias)},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--backbone-dir", type=Path)
    parser.add_argument("--embodiment-tag", default=DEFAULT_TAG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = (args.output or root / "reports" / "groot_model_smoke.json").resolve()
    if not output.is_relative_to(root):
        parser.error("Output must stay within the project")
    model = root / "models" / "GR00T-N1.7-3B"
    report = {
        "status": "not_started", "synthetic_input": True, "task_success": False,
        "b601_policy_validated": False, "physical_demonstration": False,
        "torch_imported": False, "gpu_initialized": False, "prediction_calls": 0,
        "model": "nvidia/GR00T-N1.7-3B",
        "model_revision": "373d34e2723d928870157d07dc216a19a624b5bb",
        "memory_fraction_limit": 0.20,
        "contract_note": "Native DROID runtime smoke using original checkpoint statistics; no B601 adaptation or robot motion.",
    }
    code = 2
    try:
        tag = args.embodiment_tag.lower()
        modality, stats, metadata = inspect_checkpoint(model, tag)
        report.update(metadata)
        if not args.execute:
            report["status"] = "inspected_without_model_load"
            code = 0
        else:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not visible.startswith("GPU-") or "," in visible or any(c.isspace() for c in visible):
                raise ValueError("Require exactly one GPU UUID selected by the coordinating gpu_guard")
            for filename, size in SHARD_BYTES.items():
                if (model / filename).stat().st_size != size:
                    raise ValueError(f"Model shard is incomplete: {filename}")
            backbone = args.backbone_dir or root / "models" / "Cosmos-Reason2-2B"
            report.update(prepare_runtime_view(root, model, backbone))
            runtime_caches = {
                "TRITON_CACHE_DIR": root / "cache" / "triton",
                "TORCHINDUCTOR_CACHE_DIR": root / "cache" / "torchinductor",
                "CUDA_CACHE_PATH": root / "cache" / "nv" / "ComputeCache",
                "TMPDIR": root / "cache" / "tmp",
            }
            for directory in runtime_caches.values():
                directory.mkdir(parents=True, exist_ok=True)
            os.chdir(root)
            os.environ.update(
                HF_HOME=str(root / "cache" / "huggingface"),
                HF_HUB_CACHE=str(root / "cache" / "huggingface" / "hub"),
                TORCH_HOME=str(root / "cache" / "torch"),
                XDG_CACHE_HOME=str(root / "cache" / "xdg"),
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                WANDB_MODE="disabled", WANDB_SILENT="true",
                NO_ALBUMENTATIONS_UPDATE="1",
                **{key: str(value) for key, value in runtime_caches.items()},
            )
            import numpy as np
            import torch
            report["torch_imported"] = True
            torch.set_num_threads(2)
            torch.set_num_interop_threads(2)
            torch.cuda.set_per_process_memory_fraction(0.20, device=0)
            report.update(gpu_initialized=True, gpu_uuid=visible)
            torch.manual_seed(0)
            from gr00t.policy.gr00t_policy import Gr00tPolicy

            started = time.monotonic()
            policy = Gr00tPolicy(tag, report["runtime_model_directory"], device="cuda:0", strict=True)
            report["load_seconds"] = round(time.monotonic() - started, 3)
            observation = {"video": {}, "state": {}, "language": {}}
            yy, xx = np.indices((256, 256))
            for camera_index, key in enumerate(modality["video"]["modality_keys"]):
                frames = []
                for frame_index in range(report["video_history_frames"]):
                    image = np.empty((256, 256, 3), dtype=np.uint8)
                    image[:, :, 0] = (xx + frame_index * 17) % 256
                    image[:, :, 1] = (yy + camera_index * 23) % 256
                    image[:, :, 2] = 40 + camera_index * 60
                    frames.append(image)
                observation["video"][key] = np.stack(frames)[None, ...]
            for key in modality["state"]["modality_keys"]:
                value = np.asarray(stats["state"][key]["mean"], dtype=np.float32)
                if key == "eef_9d":
                    value[3:] = [1, 0, 0, 0, 1, 0]
                observation["state"][key] = np.repeat(value[None, None, :], len(modality["state"]["delta_indices"]), axis=1)
            for key in modality["language"]["modality_keys"]:
                observation["language"][key] = [["Pick up the red block and place it in the tray."]]
            report["input_shapes"] = {kind: {key: list(value.shape) for key, value in observation[kind].items()}
                                      for kind in ["video", "state"]}
            torch.cuda.reset_peak_memory_stats(0)
            started = time.monotonic()
            report["prediction_calls"] = 1
            with torch.inference_mode():
                actions, _ = policy.get_action(observation)
            torch.cuda.synchronize(0)
            validate_native_action_widths(actions, report["action_dimensions"])
            if not all(np.isfinite(value).all() for value in actions.values()):
                raise ValueError("Non-finite native action returned")
            report.update(
                status="passed_synthetic_model_forward",
                prediction_seconds=round(time.monotonic() - started, 3),
                action_shapes={key: list(value.shape) for key, value in actions.items()},
                first_action={key: value[0, 0].tolist() for key, value in actions.items()},
                max_memory_allocated_bytes=torch.cuda.max_memory_allocated(0),
                max_memory_reserved_bytes=torch.cuda.max_memory_reserved(0),
                torch_version=torch.__version__, device_name=torch.cuda.get_device_name(0),
                official_strict_observation_action_checks=True,
                native_action_widths_checked=True,
            )
            code = 0
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        if report["torch_imported"]:
            report.update(status="failed", traceback=traceback.format_exc())
    finally:
        report["torch_imported"] = "torch" in sys.modules
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

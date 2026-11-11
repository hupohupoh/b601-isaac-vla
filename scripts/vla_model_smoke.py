"""One bounded, synthetic SmolVLA prediction; GPU execution belongs to gpu_guard."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true", help="Only the coordinator may invoke through gpu_guard")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = (args.output or root / "reports" / "vla_model_smoke.json").resolve()
    if not output.is_relative_to(root):
        parser.error("Output must stay within the project")
    model_path = root / "models" / "SmolVLA-base"
    backbone_path = root / "models" / "SmolVLM2-500M-Video-Instruct"
    report = {
        "status": "not_started", "synthetic_input": True,
        "physical_demonstration": False, "task_success": False,
        "b601_policy_validated": False, "b601_base_executable": False,
        "torch_imported": False, "gpu_initialized": False,
        "model": "lerobot/smolvla_base",
        "model_revision": "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6",
        "prediction_calls": 0,
        "memory_fraction_limit": 0.20,
        "contract_note": "Model-level normalized synthetic input using the checkpoint's native state/action dimensions. No B601 statistics or physical action interpretation are supplied.",
    }
    result = 2
    try:
        config_data = json.loads((model_path / "config.json").read_text(encoding="utf-8-sig"))
        report.update(
            native_state_dim=config_data["input_features"]["observation.state"]["shape"][0],
            native_action_dim=config_data["output_features"]["action"]["shape"][0],
            max_state_dim=config_data["max_state_dim"],
        )
        report["synthetic_state_dim"] = report["native_state_dim"]
        if report["synthetic_state_dim"] > report["max_state_dim"]:
            raise ValueError("Synthetic state exceeds the model's supported padded state width")
        if not args.execute:
            report["status"] = "inspected_without_model_load"
            result = 0
        else:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not visible.startswith("GPU-") or "," in visible or any(c.isspace() for c in visible):
                raise ValueError("Require exactly one GPU UUID selected by the coordinating gpu_guard")
            report["gpu_uuid"] = visible
            os.environ.update(
                HF_HOME=str(root / "cache" / "huggingface"),
                TORCH_HOME=str(root / "cache" / "torch"),
                UV_CACHE_DIR=str(root / "cache" / "uv"),
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
            )
            import torch
            report["torch_imported"] = True
            torch.set_num_threads(2)
            torch.set_num_interop_threads(2)
            torch.cuda.set_per_process_memory_fraction(0.20, device=0)
            report["gpu_initialized"] = True
            torch.manual_seed(0)
            from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

            config = SmolVLAConfig.from_pretrained(str(model_path), local_files_only=True)
            config.device = "cpu"
            # The complete official policy checkpoint supplies the backbone tensors.
            # This public configuration option avoids redundantly loading separate VLM weights.
            config.load_vlm_weights = False
            config.vlm_model_name = str(backbone_path)
            started = time.monotonic()
            policy = SmolVLAPolicy.from_pretrained(
                str(model_path), config=config, local_files_only=True, strict=True,
            )
            policy.eval().to("cuda:0")
            report["load_seconds"] = round(time.monotonic() - started, 3)
            tokenizer = policy.model.vlm_with_expert.processor.tokenizer
            language = tokenizer(
                ["Pick up the red block and place it in the tray."],
                return_tensors="pt", padding="max_length", truncation=True,
                max_length=config.tokenizer_max_length,
            )
            batch = {
                OBS_STATE: torch.zeros((1, report["native_state_dim"]), dtype=torch.float32, device="cuda:0"),
                OBS_LANGUAGE_TOKENS: language["input_ids"].to("cuda:0"),
                OBS_LANGUAGE_ATTENTION_MASK: language["attention_mask"].bool().to("cuda:0"),
            }
            for index, (key, feature) in enumerate(config.image_features.items()):
                _, height, width = feature.shape
                y = torch.linspace(0, 1, height).view(1, height, 1)
                x = torch.linspace(0, 1, width).view(1, 1, width)
                image = torch.empty((1, 3, height, width), dtype=torch.float32)
                image[:, 0] = x
                image[:, 1] = y
                image[:, 2] = (index + 1) / (len(config.image_features) + 1)
                batch[key] = image.to("cuda:0")
            report["input_shapes"] = {key: list(value.shape) for key, value in batch.items()}
            torch.cuda.reset_peak_memory_stats(0)
            started = time.monotonic()
            report["prediction_calls"] = 1
            with torch.inference_mode():
                action = policy.select_action(batch)
            torch.cuda.synchronize(0)
            if not torch.isfinite(action).all().item():
                raise ValueError("Model produced a non-finite action")
            report.update(
                status="passed_synthetic_model_forward",
                prediction_seconds=round(time.monotonic() - started, 3),
                action_shape=list(action.shape), action=action.float().cpu().tolist(),
                max_memory_allocated_bytes=torch.cuda.max_memory_allocated(0),
                max_memory_reserved_bytes=torch.cuda.max_memory_reserved(0),
                torch_version=torch.__version__,
                device_name=torch.cuda.get_device_name(0),
            )
            result = 0
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        if report["torch_imported"]:
            report["status"] = "failed"
            report["traceback"] = traceback.format_exc()
    finally:
        report["torch_imported"] = "torch" in sys.modules
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())

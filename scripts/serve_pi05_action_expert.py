"""Serve a trained PI0.5 Action-Expert full-FT checkpoint on a single GPU."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from vla_policy_server import LeRobotPolicyBackend, make_policy_http_server  # noqa: E402

MIB = 1024 ** 2


def _trace(stage: str, **details) -> None:
    print(json.dumps({"stage": stage, "unix": time.time(), **details}), flush=True)


def _cuda_stats(include_process: bool = True) -> dict:
    free, total = torch.cuda.mem_get_info()
    process_mib = []
    if include_process:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()
        process_mib = [
            int(mib.strip()) for row in rows for pid, mib in [row.split(",")]
            if pid.strip() == str(os.getpid())
        ]
    return {
        "process_nvml_mib": sum(process_mib),
        "allocated_mib": round(torch.cuda.memory_allocated() / MIB, 2),
        "reserved_mib": round(torch.cuda.memory_reserved() / MIB, 2),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
        "free_mib": free // MIB,
        "total_mib": total // MIB,
    }


class MeasuredActionExpertPolicy(LeRobotPolicyBackend):
    request_number = 0

    def predict(self, observation):
        start = time.perf_counter()
        actions = super().predict(observation)
        torch.cuda.synchronize()
        self.request_number += 1
        _trace(
            "prediction",
            request=self.request_number,
            server_model_ms=round((time.perf_counter() - start) * 1000, 3),
            result_shape=list(actions.shape),
            **_cuda_stats(include_process=False),
        )
        return actions


def serve(
    checkpoint: str | Path,
    *,
    port: int,
    model_name: str,
    min_free_mib: int = 12288,
    mem_cap_mib: int = 14336,
    host: str = "127.0.0.1",
    rtc_enabled: bool = True,
    num_inference_steps: int = 5,
    compile_denoise: bool = True,
) -> None:
    started = time.perf_counter()
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    ckpt_path = ckpt_path.resolve()
    assert torch.cuda.device_count() == 1, "Expected exactly one selected physical GPU"
    free, total = torch.cuda.mem_get_info()
    if free < min_free_mib * MIB:
        raise SystemExit(f"Available GPU memory dropped below {min_free_mib} MiB: {free // MIB} MiB")
    torch.cuda.set_per_process_memory_fraction(min(1.0, mem_cap_mib * MIB / total))
    _trace("cuda_start", pid=os.getpid(), torch=torch.__version__, **_cuda_stats())
    backend = MeasuredActionExpertPolicy(
        ckpt_path,
        policy_type="pi05",
        device="cuda",
        threads=2,
        tokenizer=ckpt_path / "tokenizer",
        rtc_enabled=rtc_enabled,
        num_inference_steps=num_inference_steps,
        compile_denoise=compile_denoise,
    )
    backend.model_name = model_name
    torch.cuda.synchronize()
    _trace(
        "model_loaded",
        load_s=round(time.perf_counter() - started, 3),
        checkpoint=str(ckpt_path),
        cameras=backend.camera_keys(),
        model_dtype=str(backend.cfg.dtype),
        **_cuda_stats(),
    )
    if compile_denoise:
        t_warm = time.perf_counter()
        backend.warmup()
        _trace("warmup_done", warmup_s=round(time.perf_counter() - t_warm, 3), num_inference_steps=num_inference_steps)
    with make_policy_http_server(backend, host=host, port=port, device="cuda") as server:
        _trace("listening", port=server.server_port, model=model_name)
        server.serve_forever()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--min-free-mib", type=int, default=12288)
    p.add_argument("--mem-cap-mib", type=int, default=14336)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args(argv)
    serve(
        args.checkpoint,
        port=args.port,
        model_name=args.model_name,
        min_free_mib=args.min_free_mib,
        mem_cap_mib=args.mem_cap_mib,
        host=args.host,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

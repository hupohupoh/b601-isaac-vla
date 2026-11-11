"""Small real CUDA check, launched only through gpu_guard.py on the remote host."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible.startswith('GPU-') or ',' in visible:
        raise RuntimeError('Require exactly one GPU UUID selected by gpu_guard.py')
    start = time.monotonic()
    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Require exactly one visible CUDA device')
    torch.cuda.set_per_process_memory_fraction(0.20, 0)
    torch.cuda.reset_peak_memory_stats()
    results = {}
    with torch.inference_mode():
        for name, dtype in [('float32', torch.float32), ('bfloat16', torch.bfloat16)]:
            a = torch.ones((512, 512), dtype=dtype, device='cuda:0')
            b = a @ a
            torch.cuda.synchronize()
            if not torch.all(b == 512).item():
                raise RuntimeError(f'{name} matrix multiplication produced wrong values')
            results[name] = {'shape': list(b.shape), 'all_values_equal_512': True}
    report = {
        'status': 'passed_cuda_smoke', 'gpu_uuid': visible,
        'gpu_name': torch.cuda.get_device_name(0),
        'device_capability': list(torch.cuda.get_device_capability(0)),
        'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
        'visible_device_count': torch.cuda.device_count(), 'results': results,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'elapsed_s': round(time.monotonic() - start, 3),
        'scope': 'CUDA FP32/BF16 runtime only; no VLA weights, training, or task success',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

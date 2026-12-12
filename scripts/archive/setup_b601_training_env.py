"""Create a separate training environment; keep the proven P0 environment frozen."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def setup(project):
    project=project.resolve();baseline=project/"environments/smolvla-py312/bin/python"
    target=project/"environments/smolvla-train-py312"
    marker=project/"environments/smolvla-training-setup.json"
    uv=Path.home()/".local/bin/uv"
    if target.exists() and not marker.exists():raise FileExistsError("Refusing to alter an unrelated existing environment")
    os.environ.update(CUDA_VISIBLE_DEVICES="",UV_CACHE_DIR=str(project/"cache/uv"),
        TMPDIR=str(project/"cache/tmp"),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    (project/"cache/tmp").mkdir(parents=True,exist_ok=True)
    if not target.exists():subprocess.run([str(uv),"venv",str(target),"--python",str(baseline)],check=True)
    marker.write_text(json.dumps({"environment":str(target),"baseline_unchanged":True,"status":"installing"},indent=2)+"\n")
    frozen=(project/"environments/smolvla-freeze.txt").read_text().splitlines()
    exclude=("huggingface-hub==","fsspec==","httpx2==","httpcore2==")
    retained=[line for line in frozen if line.strip() and not line.startswith(exclude)]
    base_req=project/"environments/smolvla-training-base.txt"
    base_req.write_text("\n".join(retained)+"\n")
    command=[str(uv),"pip","install","--python",str(target/"bin/python"),"--no-deps","-r",str(base_req)]
    # Cached copies of the already tested torch/CUDA packages avoid new large downloads.
    result=subprocess.run(command+["--offline"])
    if result.returncode:
        subprocess.run(command+["--extra-index-url","https://download.pytorch.org/whl/cu128",
            "--index-strategy","unsafe-best-match"],check=True)
    data_req=project/"environments/smolvla-training-data.txt"
    data_req.write_text("\n".join(["huggingface-hub==1.31.0","fsspec==2026.2.0",
        "httpx==0.28.1","httpcore==1.0.9","datasets==4.8.0","pandas==2.3.3",
        "pyarrow==26.0.1","av==15.1.0","jsonlines==4.0.0"])+"\n")
    constraints=project/"environments/smolvla-training-constraints.txt"
    constraints.write_text("\n".join(line for line in retained if not line.startswith("-e "))+"\n")
    subprocess.run([str(uv),"pip","install","--python",str(target/"bin/python"),
        "-r",str(data_req),"-c",str(constraints)],check=True)
    subprocess.run([str(uv),"pip","check","--python",str(target/"bin/python")],check=True)
    result=subprocess.check_output([str(uv),"pip","freeze","--python",str(target/"bin/python")],text=True)
    (project/"environments/smolvla-training-freeze.txt").write_text(result)
    marker.write_text(json.dumps({"environment":str(target),"baseline_unchanged":True,
        "status":"installed_and_pip_check_passed","gpu_used":False},indent=2)+"\n")
    print(marker.read_text(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--project",type=Path,required=True)
    args=p.parse_args();setup(args.project)

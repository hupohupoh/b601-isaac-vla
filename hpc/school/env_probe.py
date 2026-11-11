"""Read-only environment/GPU discovery inside a school Slurm allocation."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def run(command):
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                universal_newlines=True, timeout=30)
        return {"exit_code": result.returncode, "output": result.stdout}
    except Exception as exc:
        return {"error_type": type(exc).__name__, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Must run inside a Slurm allocation")
    report = {"scope": "discovery only; no Kit, rendering, CUDA kernels or robot motion",
              "python": sys.version, "platform": platform.platform(),
              "os_release": Path("/etc/os-release").read_text(),
              "scheduler": {key: os.environ.get(key) for key in [
                  "SLURM_JOB_ID", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "SLURM_JOB_NODELIST",
                  "SLURM_JOB_PARTITION", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"]}}
    version = Path("/isaac-sim/VERSION")
    report["isaac_version_file"] = version.read_text().strip() if version.exists() else None
    report["packages"] = {}
    for name in ["isaacsim", "torch", "numpy", "omni-replicator-core"]:
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    command = ["nvidia-smi", "--query-gpu=index,uuid,name,pci.bus_id,driver_version,memory.total,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    report["nvidia_smi"] = run(command)
    rows = []
    if report["nvidia_smi"].get("exit_code") == 0:
        keys = ["index", "uuid", "name", "pci_bus_id", "driver_version", "total_mib", "used_mib", "utilization"]
        for parts in csv.reader(report["nvidia_smi"]["output"].splitlines(), skipinitialspace=True):
            if len(parts) == len(keys):
                rows.append(dict(zip(keys, [v.strip() for v in parts])))
    report["gpu_inventory"] = rows
    try:
        from vulkan_devices import allocated_gpu, enumerate_vulkan_devices, renderer_index
        report["allocated_gpu"] = allocated_gpu(rows, report["scheduler"])
        report["vulkan_devices"] = enumerate_vulkan_devices()
        report["selected_vulkan_index"] = renderer_index(report["vulkan_devices"], report["allocated_gpu"]["uuid"])
        report["gpu_mapping_verified"] = True
    except Exception as exc:
        report["gpu_mapping_verified"] = False
        report["gpu_mapping_error"] = "%s: %s" % (type(exc).__name__, exc)
    report["device_access"] = []
    for path in sorted(Path("/dev").glob("nvidia[0-9]*")):
        try:
            fd = os.open(str(path), os.O_RDWR)
            os.close(fd)
            row = {"path": str(path), "open_allowed": True}
        except OSError as exc:
            row = {"path": str(path), "open_allowed": False, "errno": exc.errno}
        report["device_access"].append(row)
    report["vulkaninfo_path"] = shutil.which("vulkaninfo")
    if report["vulkaninfo_path"]:
        report["vulkaninfo"] = run([report["vulkaninfo_path"], "--summary"])
    report["vulkan_icds"] = {}
    for directory in ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"]:
        for path in Path(directory).glob("*.json"):
            report["vulkan_icds"][str(path)] = path.read_text(errors="replace")
    report["dynamic_libraries"] = run(["sh", "-c", "ldconfig -p | grep -E 'libvulkan|libGLX_nvidia|libnvidia-glcore' | head -20"])
    report["status"] = "discovery_complete"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

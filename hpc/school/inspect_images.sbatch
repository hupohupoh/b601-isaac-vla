#!/bin/bash
#SBATCH -p node
#SBATCH -A 2242211591
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 00:02:00
#SBATCH -J b601_image_versions
#SBATCH -o /share/home/2242211591/sirui_pj/b601_isaac_vla/reports/hpc/images_%j.out
#SBATCH -e /share/home/2242211591/sirui_pj/b601_isaac_vla/reports/hpc/images_%j.err
set -euo pipefail
python3 - <<'PY'
from pathlib import Path
import json, subprocess, os
r = Path.home()
result = {'job_id': os.environ['SLURM_JOB_ID'], 'gpu_requested': False, 'images': []}
for name in ['biped-sandbox.sif', 'biped-train.sif']:
    image = r / name
    completed = subprocess.run(['singularity', 'exec', '--cleanenv', str(image),
                                '/bin/cat', '/isaac-sim/VERSION'],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True, timeout=40)
    result['images'].append({'name': name, 'exit_code': completed.returncode,
                             'isaac_version': completed.stdout.strip(),
                             'stderr': completed.stderr.strip()})
target = r / 'sirui_pj/b601_isaac_vla/reports/hpc/image_versions.json'
target.write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
PY

"""Bound one RGB smoke to the GPU allocated by Slurm, never another job's GPU."""
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def process_conflict(processes, allocated_uuid, child_pid):
    for gpu, pid in processes:
        if pid == child_pid and gpu != allocated_uuid:
            return "Our child appeared on a GPU outside its Slurm allocation"
        if gpu == allocated_uuid and pid != child_pid:
            return "Another compute process appeared on the allocated GPU"
    return None


def processes():
    output = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
        text=True, timeout=15)
    return [(v[0].strip(), int(v[1])) for v in csv.reader(output.splitlines()) if v]


def gpu_usage(gpu_uuid):
    output = subprocess.check_output([
        'nvidia-smi', '-i', gpu_uuid, '--query-gpu=uuid,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True, timeout=15)
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or rows[0][0].strip() != gpu_uuid:
        raise RuntimeError('Allocated GPU disappeared or is ambiguous')
    return {'used_mib': int(rows[0][1]), 'utilization': int(rows[0][2])}


def main():
    project = Path(__file__).resolve().parents[2]
    job = os.environ.get('SLURM_JOB_ID')
    if not job or not job.isdigit():
        raise RuntimeError('Must run in a Slurm allocation')
    root = project / 'reports/hpc'
    root.mkdir(parents=True, exist_ok=True)
    probe_path = root / ('render_preflight_' + job + '.json')
    subprocess.run([sys.executable, '-B', str(project / 'hpc/school/env_probe.py'),
                    '--output', str(probe_path)], check=True, timeout=60)
    probe = json.loads(probe_path.read_text())
    if probe.get('gpu_mapping_verified') is not True:
        raise RuntimeError('No verified Slurm-to-Vulkan mapping: ' + str(probe.get('gpu_mapping_error')))
    gpu = probe['allocated_gpu']['uuid']
    active_gpu = probe['selected_vulkan_index']
    report = {'job_id': job, 'gpu_uuid': gpu, 'vulkan_index': active_gpu,
              'scheduler_cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'status': 'not_started', 'samples': [], 'timeout_s': 360,
              'only_our_child_may_be_terminated': True}
    child = None
    cancelled = False
    previous = {}
    sys.path.insert(0, str(project / 'scripts'))
    from gpu_guard import stop_own_process

    def request_stop(_signum, _frame):
        nonlocal cancelled
        cancelled = True

    try:
        for sig in [signal.SIGTERM, signal.SIGINT]:
            previous[sig] = signal.signal(sig, request_stop)
        for index in range(3):
            usage = gpu_usage(gpu)
            if usage['used_mib'] > 512 or usage['utilization'] > 5 or any(u == gpu for u, _ in processes()):
                raise RuntimeError('Allocated GPU is already busy; nothing launched')
            report['samples'].append({'preflight': index, **usage})
            if index < 2:
                time.sleep(2)
        if cancelled:
            raise InterruptedError('Cancelled before launch')
        command = [sys.executable, '-B', str(project / 'hpc/school/rgb_smoke.py'),
                   '--output-dir', str(root / ('rgb_' + job)), '--active-gpu', str(active_gpu),
                   '--size', '128', '--frames', '12', '--warmup', '45']
        report['command'] = command
        started = time.monotonic()
        with (root / ('rgb_' + job + '_console.log')).open('w') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            report.update(status='running', pid=child.pid)
            while child.poll() is None:
                if cancelled:
                    raise InterruptedError('Cancelled by signal')
                if time.monotonic() - started > 360:
                    raise TimeoutError('RGB smoke exceeded wall-clock limit')
                conflict = process_conflict(processes(), gpu, child.pid)
                if conflict:
                    raise RuntimeError(conflict)
                report['samples'].append({'elapsed_s': round(time.monotonic() - started, 2), **gpu_usage(gpu)})
                time.sleep(3)
        report.update(returncode=child.returncode, elapsed_s=round(time.monotonic() - started, 3))
        result_path = root / ('rgb_' + job) / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        report['camera_status'] = result.get('status')
        report['status'] = 'passed' if child.returncode == 0 and result.get('status') == 'passed_rgb_smoke' else 'failed'
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status='aborted' if child else 'not_started', error=str(exc) or type(exc).__name__)
    finally:
        try:
            if child is not None:
                stop_own_process(child)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            (root / ('rgb_' + job + '_launcher.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(json.dumps(report, indent=2), flush=True)
    return 0 if report['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())

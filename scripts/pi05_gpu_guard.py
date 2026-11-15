"""Run one bounded smoke process only on an idle GPU; never reserve/reset a card."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time


class NoIdleGPU(RuntimeError):
    pass


def parse_inventory(output):
    rows = []
    for parts in csv.reader(output.splitlines(), skipinitialspace=True):
        if not parts:
            continue
        if len(parts) != 6:
            raise ValueError('Unreadable GPU inventory')
        index, uuid, name, total, used, util = (x.strip() for x in parts)
        row = dict(index=int(index), uuid=uuid, name=name,
                   total_mib=int(total), used_mib=int(used), utilization=int(util))
        if not uuid.startswith('GPU-') or min(row['used_mib'], row['utilization']) < 0:
            raise ValueError('Invalid GPU inventory')
        rows.append(row)
    if not rows:
        raise ValueError('Empty GPU inventory')
    return rows


def parse_processes(output):
    rows = []
    for parts in csv.reader(output.splitlines(), skipinitialspace=True):
        if not parts:
            continue
        if len(parts) != 2 or not parts[0].strip().startswith('GPU-'):
            raise ValueError('Unreadable GPU process inventory')
        rows.append((parts[0].strip(), int(parts[1].strip())))
    return rows


def foreign_processes(processes, uuid, allowed_pids):
    return {pid for gpu, pid in processes if gpu == uuid and pid not in allowed_pids}


def choose_idle(rows, occupied, preferred_uuid=None, max_used_mib=512, max_util=5):
    candidates = [r for r in rows
                  if (preferred_uuid is None or r['uuid'] == preferred_uuid)
                  and r['used_mib'] <= max_used_mib
                  and r['utilization'] <= max_util and r['uuid'] not in occupied]
    if not candidates:
        raise NoIdleGPU('No eligible idle GPU; nothing launched')
    return min(candidates, key=lambda r: (r['utilization'], r['used_mib'], r['index']))


def choose_zero_util(rows, preferred_uuid=None, min_free_mib=24576, max_util=0):
    """Launch-only sharing threshold, zero by default; explicit cap <=4 supports <5%."""
    candidates = [r for r in rows if r['utilization'] <= max_util
                  and r['total_mib'] - r['used_mib'] >= min_free_mib
                  and (preferred_uuid is None or r['uuid'] == preferred_uuid)]
    if not candidates:
        raise NoIdleGPU(f'No GPU within {max_util}% startup utilization with sufficient free memory; nothing launched')
    return min(candidates, key=lambda r: (r['utilization'], r['used_mib'], r['index']))


def process_activity(index):
    """Read per-process counters; never attribute our own utilization to a resident model."""
    output = subprocess.check_output(['nvidia-smi', 'pmon', '-i', str(index),
        '-s', 'u', '-c', '1'], text=True, timeout=15)
    result = {}
    for line in output.splitlines():
        parts = line.split()
        if not parts or parts[0].startswith('#'):
            continue
        if len(parts) < 7:
            raise ValueError('Unreadable per-process GPU activity')
        if parts[1] == '-':
            continue
        counters = [int(x) if x != '-' else 0 for x in parts[3:7]]
        if any(x < 0 or x > 100 for x in counters):
            raise ValueError('Invalid per-process utilization')
        result[int(parts[1])] = counters[0]  # SM compute, not DMA/decoder activity.
    return result


def snapshot():
    common = ['nvidia-smi', '--format=csv,noheader,nounits']
    inventory = subprocess.check_output(common + [
        '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu'],
        text=True, timeout=15)
    processes = subprocess.check_output(common + [
        '--query-compute-apps=gpu_uuid,pid'], text=True, timeout=15)
    return parse_inventory(inventory), parse_processes(processes)


def stop_own_process(child):
    if child.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(child.pid, signal.SIGTERM)
        else:
            child.terminate()
    except ProcessLookupError:
        pass  # It exited after poll(); still reap our own child below.
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            if os.name == 'posix':
                os.killpg(child.pid, signal.SIGKILL)
            else:
                child.kill()
        except ProcessLookupError:
            pass
        child.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-uuid')
    parser.add_argument('--samples', type=int, default=3)
    parser.add_argument('--interval', type=float, default=3)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--allow-existing-zero-util', action='store_true',
                        help='Explicit user override: allow resident processes on a zero-utilization card')
    parser.add_argument('--max-shared-util',type=int,default=0)
    parser.add_argument('--memory-fraction', type=float, default=0.15)
    parser.add_argument('--no-occupancy-stop', action='store_true',
                        help='Check availability only at startup; do not stop for other GPU jobs later')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if (not 0 <= args.max_shared_util <= 4 or not command or args.samples < 2
            or not math.isfinite(args.interval) or args.interval < 1
            or not math.isfinite(args.timeout) or args.timeout <= 0
            or not math.isfinite(args.memory_fraction) or not 0 < args.memory_fraction <= 1):
        parser.error('Require a command, >=2 samples, finite interval>=1, finite timeout>0')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'not_started', 'samples': [], 'command': command,
              'advisory_lock_only': True, 'external_jobs_can_start': True,
              'allow_existing_zero_util': args.allow_existing_zero_util,
              'max_shared_util': args.max_shared_util,
              'no_occupancy_stop': args.no_occupancy_stop}
    child = None
    lock_file = None
    interrupted = None
    previous_handlers = {}

    def request_stop(signum, _frame):
        # Defer cancellation until Popen has returned its owned child handle.
        nonlocal interrupted
        interrupted = signum

    def check_stop():
        if interrupted is not None:
            raise InterruptedError(f'Interrupted by signal {interrupted}')

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, request_stop)
        preferred = args.gpu_uuid
        for i in range(args.samples):
            check_stop()
            rows, processes = snapshot()
            selected = (choose_zero_util(rows, preferred, max_util=args.max_shared_util) if args.allow_existing_zero_util
                        else choose_idle(rows, {u for u, _ in processes}, preferred))
            preferred = selected['uuid']
            report['samples'].append(selected)
            if i + 1 < args.samples:
                time.sleep(args.interval)
        report['gpu_uuid'] = preferred
        lock_path = args.report.parent / (preferred + '.lock')
        lock_file = lock_path.open('a+')
        if os.name == 'posix':
            import fcntl
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Recheck after lock; only our own launchers honor this advisory lock.
        rows, processes = snapshot()
        selected = (choose_zero_util(rows, preferred, max_util=args.max_shared_util) if args.allow_existing_zero_util
                    else choose_idle(rows, {u for u, _ in processes}, preferred))
        baseline = foreign_processes(processes, preferred, set()) if args.allow_existing_zero_util else set()
        if args.allow_existing_zero_util:
            activity = process_activity(selected['index'])
            # User explicitly defines overall utilization=0 as available. pmon's
            # historical one-second counters are recorded, not a stricter gate.
            report['preflight_process_sm_utilization'] = activity
            report['baseline_resident_pids'] = sorted(baseline)
            report['memory_fraction'] = args.memory_fraction
        check_stop()
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=preferred, OMP_NUM_THREADS='2',
                   MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                   TOKENIZERS_PARALLELISM='false')
        if args.allow_existing_zero_util:
            env['B601_GPU_MEMORY_FRACTION'] = str(args.memory_fraction)
        start = time.monotonic()
        resident_busy_samples = 0
        with args.report.with_suffix('.log').open('w', encoding='utf-8') as log:
            child = subprocess.Popen(command, env=env, stdout=log,
                                     stderr=subprocess.STDOUT,
                                     start_new_session=(os.name == 'posix'))
            report['pid'] = child.pid
            report['status'] = 'running'
            while child.poll() is None:
                check_stop()
                if time.monotonic() - start > args.timeout:
                    raise TimeoutError('Smoke process exceeded time limit')
                if args.no_occupancy_stop:
                    time.sleep(args.interval)
                    continue
                rows, processes = snapshot()
                if sum(row['uuid'] == preferred for row in rows) != 1:
                    raise NoIdleGPU('Selected GPU missing or duplicated during monitoring')
                foreign = foreign_processes(processes, preferred, {child.pid} | baseline)
                if foreign:
                    raise NoIdleGPU('Another compute process appeared; stop only our process')
                if args.allow_existing_zero_util:
                    activity = process_activity(selected['index'])
                    active = {pid for pid in baseline if activity.get(pid, 0) > 5}
                    resident_busy_samples = resident_busy_samples + 1 if active else 0
                    if resident_busy_samples >= 3:
                        report['active_resident_pids'] = sorted(active)
                        raise NoIdleGPU('Resident process resumed GPU work; stop only our process')
                check_stop()
                time.sleep(args.interval)
            check_stop()
            report['returncode'] = child.returncode
            report['elapsed_s'] = round(time.monotonic() - start, 3)
            report['status'] = 'passed' if child.returncode == 0 else 'failed'
    except (Exception, KeyboardInterrupt) as exc:
        report['status'] = 'aborted' if child is not None else 'not_started'
        report['error'] = str(exc) or type(exc).__name__
    finally:
        try:
            if child is not None:
                stop_own_process(child)
        except Exception as exc:
            report['status'] = 'aborted'
            report['cleanup_error'] = str(exc)
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
        if lock_file is not None:
            lock_file.close()
        args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2), flush=True)
    return 0 if report['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())

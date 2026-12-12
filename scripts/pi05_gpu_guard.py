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


def required_gpu_count(estimated_vram_gb):
    return 2 if estimated_vram_gb > 80.0 else 1


def required_free_mib(estimated_vram_gb, headroom_gb=2.0, num_gpus=None):
    gpus = required_gpu_count(estimated_vram_gb) if num_gpus is None else num_gpus
    return math.ceil((estimated_vram_gb / gpus + headroom_gb) * 1024)


def choose_for_vram(rows, estimated_vram_gb, *, headroom_gb=2.0, preferred_uuids=None, max_util=None):
    """Select 1 GPU (<80G) or 2 GPUs (>80G) whose free VRAM fits estimate + headroom."""
    num_gpus = required_gpu_count(estimated_vram_gb)
    need_mib = required_free_mib(estimated_vram_gb, headroom_gb=headroom_gb, num_gpus=num_gpus)
    if preferred_uuids is not None and len(preferred_uuids) != num_gpus:
        raise NoIdleGPU(f'Expected {num_gpus} preferred GPU UUID(s) for {estimated_vram_gb:.2f} GiB; got {len(preferred_uuids)}')
    candidates = [
        r for r in rows
        if (preferred_uuids is None or r['uuid'] in preferred_uuids)
        and (max_util is None or r['utilization'] <= max_util)
        and (r['total_mib'] - r['used_mib']) >= need_mib
    ]
    candidates.sort(key=lambda r: (r['utilization'], -(r['total_mib'] - r['used_mib']), r['index']))
    if len(candidates) < num_gpus:
        raise NoIdleGPU(
            f'Need {num_gpus} GPU(s) with >= {need_mib} MiB free '
            f'(estimated {estimated_vram_gb:.2f} GiB + {headroom_gb:.2f} GiB headroom); '
            f'found {len(candidates)} eligible'
        )
    return candidates[:num_gpus]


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
    parser.add_argument('--allow-shared-vram', action='store_true',
                        help='Allow sharing GPUs with active other-user processes when free VRAM fits; never stop for others')
    parser.add_argument('--estimated-vram-gb', type=float, default=None,
                        help='Estimated peak VRAM in GiB (<80 -> 1 GPU, >80 -> 2 GPUs)')
    parser.add_argument('--vram-headroom-gb', type=float, default=2.0,
                        help='Per-GPU free VRAM safety headroom in GiB')
    parser.add_argument('--max-shared-util', type=int, default=0)
    parser.add_argument('--memory-fraction', type=float, default=0.15)
    parser.add_argument('--no-occupancy-stop', action='store_true',
                        help='Check availability only at startup; do not stop for other GPU jobs later')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if (not 0 <= args.max_shared_util <= 4 or not command or args.samples < 2
            or not math.isfinite(args.interval) or args.interval < 1
            or not math.isfinite(args.timeout) or args.timeout <= 0
            or not math.isfinite(args.memory_fraction) or not 0 < args.memory_fraction <= 1
            or not math.isfinite(args.vram_headroom_gb) or args.vram_headroom_gb < 0
            or (args.estimated_vram_gb is not None
                and (not math.isfinite(args.estimated_vram_gb) or args.estimated_vram_gb <= 0))):
        parser.error('Require a command, >=2 samples, finite interval>=1, finite timeout>0, and valid VRAM params')
    effective_no_occupancy_stop = args.no_occupancy_stop or args.allow_shared_vram
    allow_resident = args.allow_existing_zero_util or args.allow_shared_vram
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {'status': 'not_started', 'samples': [], 'command': command,
              'advisory_lock_only': True, 'external_jobs_can_start': True,
              'allow_existing_zero_util': args.allow_existing_zero_util,
              'allow_shared_vram': args.allow_shared_vram,
              'max_shared_util': args.max_shared_util,
              'no_occupancy_stop': effective_no_occupancy_stop}
    if args.estimated_vram_gb is not None:
        num_gpus_target = required_gpu_count(args.estimated_vram_gb)
        report['estimated_vram_gb'] = args.estimated_vram_gb
        report['vram_headroom_gb'] = args.vram_headroom_gb
        report['num_gpus'] = num_gpus_target
        report['required_free_mib_per_gpu'] = required_free_mib(
            args.estimated_vram_gb, headroom_gb=args.vram_headroom_gb, num_gpus=num_gpus_target
        )
    child = None
    lock_files = []
    interrupted = None
    previous_handlers = {}

    def select_gpus(rows, processes, preferred_uuids):
        if args.estimated_vram_gb is not None:
            if args.allow_shared_vram:
                pool = rows
                max_util = None
            elif args.allow_existing_zero_util:
                pool = rows
                max_util = args.max_shared_util
            else:
                occupied = {u for u, _ in processes}
                pool = [r for r in rows if r['uuid'] not in occupied and r['used_mib'] <= 512 and r['utilization'] <= 5]
                max_util = 5
            return choose_for_vram(
                pool,
                args.estimated_vram_gb,
                headroom_gb=args.vram_headroom_gb,
                preferred_uuids=preferred_uuids,
                max_util=max_util,
            )
        pref_one = preferred_uuids[0] if preferred_uuids else None
        chosen = (choose_zero_util(rows, pref_one, max_util=args.max_shared_util) if args.allow_existing_zero_util
                  else choose_idle(rows, {u for u, _ in processes}, pref_one))
        return [chosen]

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
        preferred_uuids = ([u.strip() for u in args.gpu_uuid.split(',') if u.strip()]
                           if args.gpu_uuid else None)
        selected_list = []
        for i in range(args.samples):
            check_stop()
            rows, processes = snapshot()
            selected_list = select_gpus(rows, processes, preferred_uuids)
            preferred_uuids = [s['uuid'] for s in selected_list]
            report['samples'].append(selected_list[0] if len(selected_list) == 1 else selected_list)
            if i + 1 < args.samples:
                time.sleep(args.interval)
        preferred = ','.join(preferred_uuids)
        report['gpu_uuid'] = preferred
        report['gpu_uuids'] = preferred_uuids
        report['num_gpus'] = len(preferred_uuids)
        for uuid in sorted(preferred_uuids):
            lock_path = args.report.parent / (uuid + '.lock')
            lf = lock_path.open('a+')
            lock_files.append(lf)
            if os.name == 'posix':
                import fcntl
                fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Recheck after lock; only our own launchers honor this advisory lock.
        rows, processes = snapshot()
        selected_list = select_gpus(rows, processes, preferred_uuids)
        selected = selected_list[0]
        baseline = set()
        if allow_resident:
            for uuid in preferred_uuids:
                baseline |= foreign_processes(processes, uuid, set())
            report['preflight_process_sm_utilization'] = (
                process_activity(selected['index']) if len(selected_list) == 1
                else {s['uuid']: process_activity(s['index']) for s in selected_list}
            )
            report['baseline_resident_pids'] = sorted(baseline)
            report['memory_fraction'] = args.memory_fraction
        check_stop()
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=preferred, OMP_NUM_THREADS='2',
                   MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                   TOKENIZERS_PARALLELISM='false')
        if allow_resident:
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
                if effective_no_occupancy_stop:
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
        for lf in lock_files:
            lf.close()
        args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2), flush=True)
    return 0 if report['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())

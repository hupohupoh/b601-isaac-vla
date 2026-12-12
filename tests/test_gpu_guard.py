import importlib.util
import io
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest import mock


PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'gpu_guard.py'
spec = importlib.util.spec_from_file_location('gpu_guard', PATH)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class GPUSelectionTests(unittest.TestCase):
    def test_explicit_zero_util_sharing_prefers_lower_memory(self):
        rows = guard.parse_inventory('0, GPU-a, A800, 81920, 14731, 0\n4, GPU-b, A800, 81920, 8003, 0')
        self.assertEqual(guard.choose_zero_util(rows)['uuid'], 'GPU-b')
        rows[1]['utilization'] = 1
        self.assertEqual(guard.choose_zero_util(rows)['uuid'], 'GPU-a')
        rows[0]['used_mib'] = 70000
        with self.assertRaises(guard.NoIdleGPU):
            guard.choose_zero_util(rows)

    def test_per_process_activity_ignores_comments_and_idle_dashes(self):
        output = '# gpu pid type sm mem enc dec\n4 999 C - - - - - - python\n4 123 C 90 15 0 0 0 0 python\n'
        with mock.patch.object(guard.subprocess, 'check_output', return_value=output):
            self.assertEqual(guard.process_activity(4), {999: 0, 123: 90})

    def setUp(self):
        self.rows = guard.parse_inventory(
            '0, GPU-busy, A800, 81920, 60000, 90\n'
            '2, GPU-idle, A800, 81920, 17, 0\n'
        )

    def test_idle_selection_requires_no_foreign_compute_process(self):
        self.assertEqual(guard.choose_idle(self.rows, set())['uuid'], 'GPU-idle')
        with self.assertRaises(guard.NoIdleGPU):
            guard.choose_idle(self.rows, {'GPU-idle'})

    def test_low_utilization_with_high_memory_is_not_idle(self):
        rows = guard.parse_inventory('0, GPU-shared, A800, 81920, 5000, 0')
        with self.assertRaises(guard.NoIdleGPU):
            guard.choose_idle(rows, set())

    def test_busy_preferred_gpu_does_not_fall_back_to_other_card(self):
        with self.assertRaises(guard.NoIdleGPU):
            guard.choose_idle(self.rows, set(), preferred_uuid='GPU-busy')

    def test_unknown_or_unreadable_occupancy_fails_closed(self):
        with self.assertRaises(ValueError):
            guard.parse_inventory('0, GPU-a, A800, 81920, N/A, 0')
        with self.assertRaises(ValueError):
            guard.parse_inventory('')

    def test_uuid_process_filter_is_exact(self):
        rows = guard.parse_processes('GPU-a, 12\nGPU-a2, 13\n')
        self.assertEqual(guard.foreign_processes(rows, 'GPU-a', {12}), set())
        self.assertEqual(guard.foreign_processes(rows, 'GPU-a', {14}), {12})

    def test_tie_breaker_prefers_lower_usage(self):
        rows = guard.parse_inventory('1, GPU-b, A800, 81920, 100, 1\n2, GPU-a, A800, 81920, 17, 0')
        self.assertEqual(guard.choose_idle(rows, set())['uuid'], 'GPU-a')

    def test_vram_budget_selects_one_or_two_gpus_and_allows_shared_cards(self):
        rows = guard.parse_inventory(
            '0, GPU-busy-tight, A800, 81920, 75000, 100\n'
            '3, GPU-busy-room, A800, 81920, 30000, 75\n'
            '4, GPU-shared-idle, A800, 81920, 59419, 0\n'
        )
        # 14 GiB + 2 GiB headroom = 16 GiB = 16384 MiB -> fits on GPU 4 (22501 MiB free, 0% util)
        picked = guard.choose_for_vram(rows, 14.0, headroom_gb=2.0)
        self.assertEqual([r['uuid'] for r in picked], ['GPU-shared-idle'])

        # 40 GiB + 2 GiB headroom = 42 GiB -> GPU 4 only has ~22 GiB free, so GPU 3 (~50.7 GiB free) is chosen despite 75% util
        picked_40 = guard.choose_for_vram(rows, 40.0, headroom_gb=2.0)
        self.assertEqual([r['uuid'] for r in picked_40], ['GPU-busy-room'])

        # >80 GiB -> requires 2 GPUs each with >= (90/2 + 2)*1024 = 48128 MiB free
        two_ok = guard.parse_inventory(
            '0, GPU-0, A800, 81920, 20000, 20\n'
            '1, GPU-1, A800, 81920, 25000, 10\n'
            '2, GPU-2, A800, 81920, 70000, 90\n'
        )
        picked_two = guard.choose_for_vram(two_ok, 90.0, headroom_gb=2.0)
        self.assertEqual(len(picked_two), 2)
        self.assertEqual({r['uuid'] for r in picked_two}, {'GPU-0', 'GPU-1'})

        # Insufficient free VRAM fails closed instead of OOMing
        with self.assertRaises(guard.NoIdleGPU):
            guard.choose_for_vram(rows, 25.0, headroom_gb=2.0, max_util=0)


class GPUGuardLifecycleTests(unittest.TestCase):
    """No GPU or subprocess is used; exercise the launch/abort boundary itself."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.report = Path(self.temp.name) / 'run.json'
        self.rows = guard.parse_inventory('0, GPU-idle, A800, 81920, 17, 0')
        self.idle = (self.rows, [])
        self.child = mock.Mock(pid=1234, returncode=None)
        self.child.poll.return_value = None

    def run_main(self, snapshots, *, extra=(), sleep_effect=None):
        argv = ['gpu_guard.py', '--samples', '2', '--interval', '1',
                '--report', str(self.report), *extra, '--', 'fake-smoke']
        with mock.patch('sys.argv', argv), \
             mock.patch.object(guard, 'snapshot', side_effect=snapshots) as snapshots_mock, \
             mock.patch.object(guard.subprocess, 'Popen', return_value=self.child) as launch, \
             mock.patch.object(guard, 'stop_own_process') as stop, \
             mock.patch.object(guard.time, 'sleep', side_effect=sleep_effect), \
             mock.patch('sys.stdout', new_callable=io.StringIO), \
             mock.patch('sys.stderr', new_callable=io.StringIO):
            try:
                result = guard.main()
            except KeyboardInterrupt:
                self.fail('Guard leaked KeyboardInterrupt instead of cleaning up its child')
        return result, launch, stop, snapshots_mock

    def test_keyboard_interrupt_cleans_up_only_own_child(self):
        result, launch, stop, _ = self.run_main([self.idle] * 3 + [KeyboardInterrupt()])
        self.assertEqual(result, 2)
        launch.assert_called_once()
        stop.assert_called_once_with(self.child)
        self.assertEqual(json.loads(self.report.read_text())['status'], 'aborted')

    def test_sigterm_requests_abort_and_restores_handler(self):
        previous = signal.getsignal(signal.SIGTERM)
        sleeps = 0
        installed = []

        def request_term(_):
            nonlocal sleeps
            sleeps += 1
            if sleeps == 2:  # First sleep is preflight; second is during smoke.
                handler = signal.getsignal(signal.SIGTERM)
                installed.append(callable(handler))
                if callable(handler):
                    handler(signal.SIGTERM, None)
                else:
                    raise RuntimeError('Missing SIGTERM handler')

        result, _, stop, _ = self.run_main([self.idle] * 5, sleep_effect=request_term)
        self.assertEqual(result, 2)
        self.assertEqual(installed, [True])
        stop.assert_called_once_with(self.child)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_selected_gpu_disappears_and_only_own_child_is_stopped(self):
        other = guard.parse_inventory('1, GPU-other, A800, 81920, 17, 0')
        result, _, stop, _ = self.run_main([self.idle] * 3 + [(other, [])])
        self.assertEqual(result, 2)
        stop.assert_called_once_with(self.child)
        self.assertIn('GPU', json.loads(self.report.read_text())['error'])

    def test_foreign_process_triggers_only_own_child_cleanup(self):
        result, _, stop, _ = self.run_main([self.idle] * 3 + [(self.rows, [('GPU-idle', 9999)])])
        self.assertEqual(result, 2)
        stop.assert_called_once_with(self.child)

    def test_monitor_query_failure_stops_only_own_child(self):
        result, _, stop, _ = self.run_main([self.idle] * 3 + [RuntimeError('query failed')])
        self.assertEqual(result, 2)
        stop.assert_called_once_with(self.child)

    def test_shared_mode_allows_baseline_idle_process_but_not_its_activation(self):
        rows = guard.parse_inventory('4, GPU-shared, A800, 81920, 8003, 0')
        shared = (rows, [('GPU-shared', 999)])
        with mock.patch.object(guard, 'process_activity', side_effect=[{999: 0}] + [{999: 12, 1234: 90}] * 3):
            result, launch, stop, _ = self.run_main([shared] * 6, extra=('--allow-existing-zero-util',))
        self.assertEqual(result, 2)
        self.assertEqual(launch.call_args.kwargs['env']['B601_GPU_MEMORY_FRACTION'], '0.15')
        stop.assert_called_once_with(self.child)
        report = json.loads(self.report.read_text())
        self.assertEqual(report['baseline_resident_pids'], [999])
        self.assertEqual(report['active_resident_pids'], [999])

    def test_our_compute_utilization_is_not_attributed_to_resident_models(self):
        rows = guard.parse_inventory('4, GPU-shared, A800, 81920, 8003, 0')
        shared = (rows, [('GPU-shared', 999)])
        running = (guard.parse_inventory('4, GPU-shared, A800, 81920, 12000, 95'), [('GPU-shared', 999), ('GPU-shared', 1234)])
        self.child.returncode = 0
        self.child.poll.side_effect = [None, 0]
        with mock.patch.object(guard, 'process_activity', side_effect=[{999: 0}, {999: 0, 1234: 95}]):
            result, _, stop, _ = self.run_main([shared] * 3 + [running], extra=('--allow-existing-zero-util',))
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(self.report.read_text())['status'], 'passed')
        stop.assert_called_once_with(self.child)

    def test_shared_mode_still_refuses_new_foreign_process(self):
        rows = guard.parse_inventory('4, GPU-shared, A800, 81920, 8003, 0')
        shared = (rows, [('GPU-shared', 999)])
        changed = (rows, [('GPU-shared', 999), ('GPU-shared', 777)])
        with mock.patch.object(guard, 'process_activity', return_value={999: 0}):
            result, _, stop, _ = self.run_main([shared] * 3 + [changed], extra=('--allow-existing-zero-util',))
        self.assertEqual(result, 2)
        stop.assert_called_once_with(self.child)

    def test_user_authorized_full_memory_mode_reaches_child(self):
        self.child.returncode = 0
        self.child.poll.return_value = 0
        with mock.patch.object(guard, 'process_activity', return_value={}):
            result, launch, _, _ = self.run_main([self.idle] * 3,
                extra=('--allow-existing-zero-util', '--memory-fraction', '1.0'))
        self.assertEqual(result, 0)
        self.assertEqual(launch.call_args.kwargs['env']['B601_GPU_MEMORY_FRACTION'], '1.0')
        self.assertEqual(json.loads(self.report.read_text())['memory_fraction'], 1.0)

    def test_startup_only_mode_does_not_query_other_processes_after_launch(self):
        self.child.returncode = 0
        self.child.poll.side_effect = [None, 0]
        result, _, _, snapshots = self.run_main([self.idle] * 3,
            extra=('--no-occupancy-stop',))
        self.assertEqual(result, 0)
        self.assertEqual(snapshots.call_count, 3)
        self.assertTrue(json.loads(self.report.read_text())['no_occupancy_stop'])

    def test_allow_shared_vram_launches_on_active_card_and_never_interrupts(self):
        rows = guard.parse_inventory('4, GPU-shared, A800, 81920, 59419, 45')
        shared = (rows, [('GPU-shared', 999)])
        self.child.returncode = 0
        self.child.poll.side_effect = [None, None, 0]
        with mock.patch.object(guard, 'process_activity', return_value={999: 45}):
            result, launch, stop, snapshots = self.run_main(
                [shared] * 3,
                extra=('--estimated-vram-gb', '14.0', '--vram-headroom-gb', '2.0', '--allow-shared-vram', '--memory-fraction', '1.0'),
            )
        self.assertEqual(result, 0)
        self.assertEqual(launch.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], 'GPU-shared')
        self.assertEqual(snapshots.call_count, 3)
        stop.assert_called_once_with(self.child)
        rep = json.loads(self.report.read_text())
        self.assertTrue(rep['allow_shared_vram'])
        self.assertTrue(rep['no_occupancy_stop'])
        self.assertEqual(rep['num_gpus'], 1)

    def test_estimated_vram_over_80gb_targets_two_gpus(self):
        rows = guard.parse_inventory(
            '0, GPU-a, A800, 81920, 10000, 10\n'
            '1, GPU-b, A800, 81920, 12000, 20\n'
        )
        shared = (rows, [('GPU-a', 101), ('GPU-b', 102)])
        self.child.returncode = 0
        self.child.poll.side_effect = [None, 0]
        with mock.patch.object(guard, 'process_activity', return_value={}):
            result, launch, _, _ = self.run_main(
                [shared] * 3,
                extra=('--estimated-vram-gb', '90.0', '--vram-headroom-gb', '2.0', '--allow-shared-vram', '--memory-fraction', '1.0'),
            )
        self.assertEqual(result, 0)
        self.assertEqual(launch.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], 'GPU-a,GPU-b')
        rep = json.loads(self.report.read_text())
        self.assertEqual(rep['num_gpus'], 2)
        self.assertEqual(rep['gpu_uuids'], ['GPU-a', 'GPU-b'])

    def test_time_limit_stops_only_own_child(self):
        with mock.patch.object(guard.time, 'monotonic', side_effect=[0, 181]):
            result, _, stop, _ = self.run_main([self.idle] * 3)
        self.assertEqual(result, 2)
        stop.assert_called_once_with(self.child)
        self.assertIn('time limit', json.loads(self.report.read_text())['error'])

    def test_busy_second_preflight_sample_never_launches(self):
        result, launch, stop, _ = self.run_main([self.idle, (self.rows, [('GPU-idle', 9999)])])
        self.assertEqual(result, 2)
        launch.assert_not_called()
        stop.assert_not_called()

    def test_nonfinite_parameters_rejected_before_any_gpu_query(self):
        for option in ('--timeout', '--interval', '--memory-fraction'):
            for value in ('nan', 'inf', '-inf'):
                with self.subTest(option=option, value=value):
                    with mock.patch.object(guard, 'snapshot') as query, \
                         mock.patch.object(guard.subprocess, 'Popen') as launch, \
                         mock.patch('sys.argv', ['gpu_guard.py', '--report', str(self.report),
                                                 f'{option}={value}', '--', 'fake-smoke']), \
                         mock.patch('sys.stderr', new_callable=io.StringIO):
                        with self.assertRaises(SystemExit) as raised:
                            guard.main()
                        self.assertEqual(raised.exception.code, 2)
                        query.assert_not_called()
                        launch.assert_not_called()


class OwnProcessTerminationTests(unittest.TestCase):
    def test_posix_exit_race_is_reaped_without_signalling_any_other_pid(self):
        child = mock.Mock(pid=1234)
        child.poll.return_value = None
        with mock.patch.object(guard.os, 'name', 'posix'), \
             mock.patch.object(guard.os, 'killpg', create=True, side_effect=ProcessLookupError) as killpg:
            try:
                guard.stop_own_process(child)
            except ProcessLookupError:
                self.fail('An already exited owned process should still be reaped')
        killpg.assert_called_once_with(child.pid, signal.SIGTERM)
        child.wait.assert_called_once_with(timeout=10)

    def test_posix_timeout_escalates_only_own_process_group(self):
        child = mock.Mock(pid=1234)
        child.poll.return_value = None
        child.wait.side_effect = [guard.subprocess.TimeoutExpired('fake-smoke', 10), 0]
        with mock.patch.object(guard.os, 'name', 'posix'), \
             mock.patch.object(guard.signal, 'SIGKILL', 9, create=True), \
             mock.patch.object(guard.os, 'killpg', create=True) as killpg:
            guard.stop_own_process(child)
        self.assertEqual(killpg.call_args_list, [mock.call(1234, signal.SIGTERM), mock.call(1234, 9)])


if __name__ == '__main__':
    unittest.main()

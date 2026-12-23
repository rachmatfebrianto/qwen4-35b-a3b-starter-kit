"""Regression tests for port selection and benchmark server cleanup."""
import argparse
import contextlib
import csv
import io
import json
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import coffee_runtime
import gpu_resources
import kit
import compare


class PortTests(unittest.TestCase):
    """Exercise actual localhost TCP sockets."""

    def test_automatic_port(self):
        self.assertGreater(kit.select_port(0), 0)

    def test_active_listener_is_rejected(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            with self.assertRaises(RuntimeError):
                kit.select_port(listener.getsockname()[1])

    def test_reuse_after_connection(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
            listener.listen()
            with socket.create_connection(('127.0.0.1', port)) as client:
                connection, _ = listener.accept()
                connection.close()
                client.recv(1)
        self.assertEqual(kit.select_port(port), port)

    def test_stop_real_child(self):
        process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        try:
            kit.stop_server(process)
            self.assertIsNotNone(process.returncode)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


class BenchmarkTests(unittest.TestCase):
    """Check that interruption saves metadata and reaps the child."""

    def test_interrupted_benchmark(self):
        args = argparse.Namespace(
            context=4096, repeats=1, port=0, profile='alder-lake-cpu',
            quant='Q2_K', model=None, startup_timeout=5,
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(kit, 'ROOT', Path(directory)), \
                    patch.object(kit, 'server_command', return_value=[
                        sys.executable, '-c', 'import time; time.sleep(60)'
                    ]), \
                    patch.object(kit, 'capture', return_value='test'), \
                    patch.object(kit, 'wait_ready', side_effect=KeyboardInterrupt), \
                    patch.object(kit, 'stop_server', wraps=kit.stop_server) as cleanup:
                with self.assertRaises(KeyboardInterrupt):
                    kit.benchmark(args)
                process = cleanup.call_args.args[0]
                self.assertIsNotNone(process.returncode)
                metadata_path = next(Path(directory).rglob('metadata.json'))
                metadata = json.loads(metadata_path.read_text())
                self.assertEqual(metadata['status'], 'interrupted')
                self.assertEqual(metadata['port'], args.port)
                self.assertTrue(metadata_path.with_name('summary.json').exists())


class ComparisonTests(unittest.TestCase):
    """Only completed runs should enter the comparison export."""

    def test_exclude_incomplete_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for status in ('complete', 'failed', 'interrupted', 'running'):
                folder = root / status
                folder.mkdir()
                metadata = {
                    'status': status, 'hostname': 'test',
                    'profile': 'alder-lake-cpu', 'quant': 'Q2_K',
                    'context': 4096, 'revision': 'test',
                    'command': ['llama-server'],
                }
                (folder / 'metadata.json').write_text(json.dumps(metadata))
                if status == 'complete':
                    summary = [{'workload': 'short', 'samples': 3,
                                'median_prefill_tok_s': 30,
                                'median_decode_tok_s': 6}]
                    (folder / 'summary.json').write_text(json.dumps(summary))
            rows = compare.collect([root])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['run'], 'complete')



class ConfigurationTests(unittest.TestCase):
    def command(self, *argv):
        args = kit.parse_args(argv)
        with patch.object(kit, 'binary', return_value=Path(__file__)):
            return kit.server_command(args)

    def test_legacy_cpu_command(self):
        cmd = self.command('bench', '--profile', 'alder-lake-cpu')
        self.assertEqual(cmd[1:], [
            '-hf', kit.REPO + ':Q2_K', '--host', '127.0.0.1', '--port', '0',
            '-ngl', '0', '-t', '4', '-tb', '12', '-c', '4096', '-b', '256',
            '-ub', '128', '-np', '1', '--no-mmproj', '--load-mode', 'mmap',
            '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU', '-fa', 'on',
            '-ctk', 'q8_0', '-ctv', 'q8_0',
        ])

    def test_legacy_hybrid_and_cache_command(self):
        profile = ['serve', '--profile', 'coffee-lake-hybrid']
        cmd = self.command(*profile)
        self.assertEqual(cmd[cmd.index('--port') + 1], '8080')
        self.assertEqual(cmd[cmd.index('-ngl') + 1], '99')
        self.assertEqual(cmd[-1], '--cpu-moe')
        cached = self.command(*profile, '--expert-cache', '256')
        self.assertEqual(cached[-4:], ['--moe-cache-mib', '256', '--moe-cache-cpu-share', '0.9'])
        custom = self.command(*profile, '--expert-cache', '3072', '--expert-cpu-share', '0')
        self.assertEqual(custom[-4:], ['--moe-cache-mib', '3072', '--moe-cache-cpu-share', '0.0'])

    def test_presets_and_threshold_defaults(self):
        for name, quant, static in (('coffee-general', 'Q2_K', 0),
                                    ('coffee-performance', 'Q2_K', 1),
                                    ('coffee-higher-precision', 'Q4_K_M', 1)):
            with self.subTest(name=name):
                args = kit.parse_args(['bench', '--preset', name, '--model', 'model.gguf'])
                self.assertEqual(args.profile, 'coffee-lake-hybrid')
                self.assertEqual((args.quant, args.static_gpu_moe_layers), (quant, static))
                self.assertEqual((args.threads, args.context, args.expert_cache, args.expert_cpu_share),
                                 (6, 32768, 3072, 0.0))
                self.assertEqual((args.max_gpu_temp, args.max_gpu_vram_mib), (85, 7680))

    def test_explicit_zero_and_other_overrides(self):
        argv = ['bench', '--preset', 'coffee-higher-precision', '--quant', 'Q2_K',
                '--threads', '4', '--context', '8192', '--expert-cache', '0',
                '--expert-cpu-share', '0.25', '--static-gpu-moe-layers', '0',
                '--max-gpu-temp', '0', '--max-gpu-vram-mib', '6500']
        args = kit.parse_args(argv)
        self.assertEqual((args.quant, args.threads, args.context), ('Q2_K', 4, 8192))
        self.assertEqual((args.max_gpu_temp, args.max_gpu_vram_mib), (0, 6500))
        cmd = self.command(*argv)
        self.assertEqual(cmd[-1], '--cpu-moe')
        self.assertNotIn('--moe-cache-mib', cmd)

    def test_invalid_options(self):
        cases = [
            ['serve', '--profile', 'alder-lake-cpu', '--expert-cache', '1'],
            ['serve', '--profile', 'alder-lake-cpu', '--expert-cpu-share', '0'],
            ['serve', '--profile', 'alder-lake-cpu', '--static-gpu-moe-layers', '1'],
            ['serve', '--profile', 'alder-lake-cpu', '--preset', 'coffee-general'],
            ['serve', '--preset', 'coffee-performance'],
            ['serve', '--preset', 'coffee-general', '--expert-cache', '-1'],
            ['serve', '--preset', 'coffee-general', '--expert-cpu-share', 'nan'],
            ['serve', '--preset', 'coffee-general', '--expert-cpu-share', '1.5'],
            ['bench', '--preset', 'coffee-general', '--max-gpu-temp', 'inf'],
            ['bench', '--preset', 'coffee-general', '--max-gpu-vram-mib', '-1'],
            ['build', '--machine', 'alder-lake', '--cuda-compat'],
            ['build', '--machine', 'coffee-lake', '--cuda-compat', '--revision', 'main'],
        ]
        for argv in cases:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    kit.parse_args(argv)
                self.assertEqual(error.exception.code, 2)

    def test_static_placement_checks_local_gguf(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model.gguf'
            argv = ('serve', '--preset', 'coffee-performance', '--model', str(model))
            metadata = {'tokenizer.ggml.tokens': ['skip', 'array'], **coffee_runtime.PILOT_METADATA}
            model.write_bytes(gguf_header(metadata))
            cmd = self.command(*argv)
            self.assertEqual(cmd[cmd.index('--n-cpu-moe') + 1], '39')
            self.assertNotIn('--cpu-moe', cmd)
            for key, value in (('general.architecture', 'other'), ('qwen4exp.block_count', 32),
                               ('qwen4exp.expert_count', 1)):
                model.write_bytes(gguf_header({**metadata, key: value}))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'requires the validated'):
                    self.command(*argv)
            model.write_bytes(b'GGUF')
            with self.assertRaisesRegex(ValueError, 'Cannot validate'):
                self.command(*argv)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux cache symlink regression')
    def test_numbered_model_symlink_retains_shard_name(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            blob = cache / 'hash-named-blob'
            blob.write_bytes(gguf_header(coffee_runtime.PILOT_METADATA))
            shard = cache / 'Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf'
            shard.symlink_to(blob)
            for profile in (('--profile', 'alder-lake-cpu'), ('--preset', 'coffee-performance')):
                with self.subTest(profile=profile):
                    command = self.command('serve', *profile, '--model', str(shard))
                    self.assertEqual(command[command.index('-m') + 1], str(shard))

    def test_capability_probe_rejects_missing_expert_flags(self):
        args = kit.parse_args(['serve', '--preset', 'coffee-general'])
        with patch.object(gpu_resources, 'query', return_value='--moe-cache-mib N'), \
                patch.object(gpu_resources, 'preflight') as preflight:
            with self.assertRaisesRegex(gpu_resources.ResourceError, '--moe-cache-cpu-share'):
                kit.hybrid_preflight(args, ['server', '--moe-cache-mib', '--moe-cache-cpu-share'])
            preflight.assert_not_called()


def gguf_header(metadata):
    def string(value):
        data = value.encode()
        return struct.pack('<Q', len(data)) + data

    entries = []
    for key, value in metadata.items():
        if isinstance(value, str):
            entry = struct.pack('<I', 8) + string(value)
        elif isinstance(value, list):
            entry = struct.pack('<IIQ', 9, 8, len(value)) + b''.join(map(string, value))
        else:
            entry = struct.pack('<II', 4, value)
        entries.append(string(key) + entry)
    return b'GGUF' + struct.pack('<IQQ', 3, 0, len(entries)) + b''.join(entries)


class BuildCompatibilityTests(unittest.TestCase):
    def test_captured_diff_checked_before_apply(self):
        original, patched = coffee_runtime.CUDA_BLOBS
        with patch.object(coffee_runtime, 'git_output', side_effect=[
            coffee_runtime.RUNTIME_REVISION, original, original, patched,
        ]), patch.object(coffee_runtime.subprocess, 'run') as run:
            self.assertEqual(coffee_runtime.apply_cuda_compatibility(Path('checkout')), 'applied')
        self.assertIn('--check', run.call_args_list[0].args[0])
        self.assertEqual(run.call_count, 2)
        self.assertNotIn('--check', run.call_args_list[1].args[0])

    def test_detect_already_applied_and_reject_other_source(self):
        original, patched = coffee_runtime.CUDA_BLOBS
        tests = [
            ([coffee_runtime.RUNTIME_REVISION, patched, original], 'already applied'),
            (['different-revision'], 'requires llama.cpp HEAD'),
            ([coffee_runtime.RUNTIME_REVISION, 'other-blob', original], 'differs from'),
            ([coffee_runtime.RUNTIME_REVISION, original, patched], 'unexpected staged content'),
        ]
        for answers, expected in tests:
            with self.subTest(expected=expected), \
                    patch.object(coffee_runtime, 'git_output', side_effect=answers), \
                    patch.object(coffee_runtime.subprocess, 'run') as run:
                if expected == 'already applied':
                    self.assertEqual(coffee_runtime.apply_cuda_compatibility(Path('checkout')), expected)
                else:
                    with self.assertRaisesRegex(RuntimeError, expected):
                        coffee_runtime.apply_cuda_compatibility(Path('checkout'))
                run.assert_not_called()

    def test_cpu_build_skips_compatibility_and_cuda_flags(self):
        args = kit.parse_args(['build', '--machine', 'alder-lake'])
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(kit, 'SOURCE', Path(directory)), patch.object(kit, 'run') as run, \
                patch.object(kit, 'capture', return_value='test'), \
                patch.object(coffee_runtime, 'apply_cuda_compatibility') as compat:
            kit.build(args)
        compat.assert_not_called()
        self.assertEqual(run.call_count, 2)
        self.assertIn('-DGGML_CUDA=OFF', run.call_args_list[0].args[0])


class GPUPreflightTests(unittest.TestCase):
    DEVICES = 'Available devices:\n  CUDA0: NVIDIA GeForce RTX 2070 (7799 MiB, 7686 MiB free)\n'
    GPU = 'NVIDIA GeForce RTX 2070, 8192, 506, 7686, 66'
    PROCESSES = 'GPU-fixture, 123, llama-server, 6492'

    def test_visible_device_memory_and_existing_compute_process(self):
        with patch.object(gpu_resources, 'query', side_effect=[self.DEVICES, self.GPU, self.PROCESSES]):
            state = gpu_resources.preflight('server', 4096, 3072)
        self.assertEqual(state['required_lower_bound_mib'], 4096)
        self.assertEqual(state['visible_free_mib'], 7686)
        self.assertEqual(state['compute_processes'][0]['process_name'], 'llama-server')

    def test_insufficient_memory_fails_before_launch(self):
        gpu = 'NVIDIA GeForce RTX 2070, 8192, 6492, 1700, 70'
        with patch.object(gpu_resources, 'query', side_effect=[self.DEVICES, gpu, self.PROCESSES]):
            with self.assertRaises(gpu_resources.ResourceError) as error:
                gpu_resources.preflight('server', 0, 3072)
        self.assertEqual(error.exception.kind, 'insufficient_vram')
        self.assertEqual(error.exception.state['visible_free_mib'], 1700)

    def test_absent_cuda_device(self):
        with patch.object(gpu_resources, 'query', return_value='Available devices:\n'):
            with self.assertRaises(gpu_resources.ResourceError) as error:
                gpu_resources.preflight('server', 0, 0)
        self.assertEqual(error.exception.kind, 'gpu_unavailable')

    def test_missing_telemetry_falls_back_to_runtime_visible_memory(self):
        with patch.object(gpu_resources, 'query',
                          side_effect=[self.DEVICES, FileNotFoundError(), FileNotFoundError()]):
            state = gpu_resources.preflight('server', 0, 3072)
        self.assertEqual(state['visible_free_mib'], 7686)
        self.assertIsNotNone(state['telemetry_error'])
        self.assertIsNotNone(state['process_query_error'])

    def test_required_memory_with_no_measurable_value(self):
        devices = 'Available devices:\n  CUDA0: NVIDIA GeForce RTX 2070\n'
        with patch.object(gpu_resources, 'query', side_effect=[devices, FileNotFoundError(), '']):
            with self.assertRaises(gpu_resources.ResourceError) as error:
                gpu_resources.preflight('server', 3000, 0)
        self.assertEqual(error.exception.kind, 'telemetry_unavailable')

    def test_thermal_and_vram_limits_are_inclusive(self):
        devices = [{'name': 'NVIDIA GeForce RTX 2070'}]
        for temp, mem, expected in [(85, 7000, 'thermal_limit'), (80, 7680, 'vram_limit')]:
            with self.subTest(expected=expected), patch.object(
                    gpu_resources, 'query',
                    return_value=f'NVIDIA GeForce RTX 2070, 8192, {mem}, 1000, {temp}'):
                with self.assertRaises(gpu_resources.ResourceError) as error:
                    gpu_resources.check_limits(devices, 85, 7680)
            self.assertEqual(error.exception.kind, expected)

    def test_fractional_temperature_and_vram_boundaries(self):
        devices = [{'name': 'GPU A'}]
        for temperature, used, expected in (('84.99', 7679, None),
                                             ('85.00', 7679, 'thermal_limit'),
                                             ('85.06', 7679, 'thermal_limit'),
                                             ('59.25', 7680, 'vram_limit')):
            telemetry = f'GPU A, 8192, {used}, 512, {temperature}'
            with self.subTest(temperature=temperature, used=used), patch.object(
                    gpu_resources, 'query', return_value=telemetry):
                if expected:
                    with self.assertRaises(gpu_resources.ResourceError) as error:
                        gpu_resources.check_limits(devices, 85, 7680)
                    self.assertEqual(error.exception.kind, expected)
                else:
                    state = gpu_resources.check_limits(devices, 85, 7680)
                    self.assertEqual(state['temperature_c'], 84.99)
                    self.assertEqual(state['used_mib'], 7679)

    def test_invalid_temperature_fails_closed_without_relaxing_memory_units(self):
        devices = [{'name': 'GPU A'}]
        cases = [('7000', temp, 'temperature_c')
                 for temp in ('N/A', 'NaN', 'inf', '-0.01', 'invalid')]
        cases.append(('7000.5', '50.25', 'used_mib'))
        for used, temperature, field in cases:
            with self.subTest(temperature=temperature, used=used), patch.object(
                    gpu_resources, 'query', return_value=f'GPU A, 8192, {used}, 1000, {temperature}'):
                with self.assertRaises(gpu_resources.ResourceError) as error:
                    gpu_resources.check_limits(devices, 85, 7680)
                self.assertEqual(error.exception.kind, 'telemetry_unavailable')
                self.assertIsNone(error.exception.state[field])

    def test_missing_or_ambiguous_guard_telemetry_fails_closed(self):
        devices = [{'name': 'GPU A'}]
        for output in ('GPU A, 8192, N/A, 1000, 60',
                       'GPU A, 8192, 6000, 2000, 60\nGPU B, 8192, 4000, 4000, 55',
                       'GPU B, 8192, 6000, 2000, 60'):
            with self.subTest(output=output), patch.object(gpu_resources, 'query', return_value=output):
                with self.assertRaises(gpu_resources.ResourceError) as error:
                    gpu_resources.check_limits(devices, 85, 7680)
            self.assertEqual(error.exception.kind, 'telemetry_unavailable')


class IntegratedBenchmarkTests(unittest.TestCase):
    RESPONSE = {'timings': {'prompt_n': 42, 'predicted_n': 128,
                            'prompt_per_second': 50, 'predicted_per_second': 20}}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = temporary.name
        self.root = Path(directory)
        self.start_patch(patch.object(kit, 'ROOT', self.root))
        self.command = self.start_patch(patch.object(
            kit, 'server_command', return_value=[sys.executable, '-c', 'import time; time.sleep(60)']))
        self.start_patch(patch.object(kit, 'capture', return_value='diagnostics'))
        self.ready = self.start_patch(patch.object(kit, 'wait_ready'))
        self.request = self.start_patch(patch.object(kit, 'api', return_value=self.RESPONSE))
        self.start_patch(patch.object(kit, 'memory_sample', return_value={}))
        self.cleanup = self.start_patch(patch.object(kit, 'stop_server', wraps=kit.stop_server))

    def start_patch(self, mock_patch):
        self.addCleanup(mock_patch.stop)
        return mock_patch.start()

    def artifacts(self):
        folder, = (self.root / 'results').iterdir()
        return folder, json.loads((folder / 'metadata.json').read_text())

    def test_warmups_do_not_enter_samples_or_summaries(self):
        args = kit.parse_args(['bench', '--profile', 'alder-lake-cpu',
                               '--repeats', '2', '--workload-warmup', '2'])
        kit.benchmark(args)
        folder, metadata = self.artifacts()
        self.assertEqual(metadata['status'], 'complete')
        self.assertEqual([r['workload'] for r in metadata['workload_warmups']],
                         ['short', 'short', 'long', 'long'])
        self.assertEqual(self.request.call_count, 9)
        with (folder / 'samples.csv').open(newline='') as file:
            self.assertEqual(len(list(csv.DictReader(file))), 4)
        self.assertEqual([row['samples'] for row in json.loads((folder / 'summary.json').read_text())],
                         [2, 2])
        self.assertIsNotNone(self.cleanup.call_args.args[0].returncode)

    def test_resource_stop_preserves_completed_sample_and_cleans_up(self):
        args = kit.parse_args(['bench', '--preset', 'coffee-general', '--repeats', '1'])
        limit = gpu_resources.ResourceError('thermal_limit', 'Reached 85 C')
        with patch.object(kit, 'hybrid_preflight', return_value={'cuda_devices': ['fixture']}), \
                patch.object(gpu_resources, 'check_limits', side_effect=[{}, {}, {}, limit]):
            with self.assertRaises(gpu_resources.ResourceError):
                kit.benchmark(args)
        folder, metadata = self.artifacts()
        self.assertEqual((metadata['status'], metadata['failure_kind']), ('failed', 'thermal_limit'))
        with (folder / 'samples.csv').open(newline='') as file:
            self.assertEqual(len(list(csv.DictReader(file))), 1)
        self.assertTrue((folder / 'short-1.json').is_file())
        self.assertEqual(compare.collect([self.root / 'results']), [])
        self.assertIsNotNone(self.cleanup.call_args.args[0].returncode)

    def test_preflight_failure_never_starts_server(self):
        args = kit.parse_args(['bench', '--preset', 'coffee-general'])
        with patch.object(kit, 'hybrid_preflight', side_effect=gpu_resources.ResourceError(
            'insufficient_vram', 'fixture low VRAM', {'visible_free_mib': 1}
        )), patch.object(kit.subprocess, 'Popen') as launch:
            with self.assertRaises(gpu_resources.ResourceError):
                kit.benchmark(args)
        launch.assert_not_called()
        _, metadata = self.artifacts()
        self.assertEqual(metadata['failure_kind'], 'insufficient_vram')
        self.assertEqual(metadata['gpu_failure_state']['visible_free_mib'], 1)

    def test_failed_server_startup_classifies_gpu_oom(self):
        args = kit.parse_args(['bench', '--profile', 'coffee-lake-hybrid'])
        self.command.return_value = [
            sys.executable, '-c',
            'import sys; print("cudaMalloc failed: out of memory", file=sys.stderr); sys.exit(7)',
        ]

        def fail_after_exit(process, port, timeout):
            process.wait(timeout=5)
            raise RuntimeError('Server exited')

        self.ready.side_effect = fail_after_exit
        with patch.object(kit, 'hybrid_preflight', return_value={'cuda_devices': ['fixture']}):
            with self.assertRaisesRegex(RuntimeError, 'Server exited'):
                kit.benchmark(args)
        _, metadata = self.artifacts()
        self.assertEqual((metadata['status'], metadata['failure_kind']), ('failed', 'gpu_oom'))
        self.assertEqual(self.cleanup.call_args.args[0].returncode, 7)

    def test_transport_failure(self):
        args = kit.parse_args(['bench', '--profile', 'alder-lake-cpu'])
        self.request.side_effect = [self.RESPONSE, kit.URLError('network closed')]
        with self.assertRaises(kit.URLError):
            kit.benchmark(args)
        _, metadata = self.artifacts()
        self.assertEqual(metadata['failure_kind'], 'transport')

    def test_invalid_runtime_response_is_not_a_quality_grade(self):
        args = kit.parse_args(['bench', '--profile', 'alder-lake-cpu'])
        self.request.side_effect = [self.RESPONSE, {}]
        with self.assertRaises(KeyError):
            kit.benchmark(args)
        _, metadata = self.artifacts()
        self.assertEqual(metadata['failure_kind'], 'runtime_response')

    def test_spawn_failure_retains_startup_metadata(self):
        args = kit.parse_args(['bench', '--profile', 'alder-lake-cpu'])
        with patch.object(kit.subprocess, 'Popen', side_effect=FileNotFoundError('server fixture')):
            with self.assertRaises(FileNotFoundError):
                kit.benchmark(args)
        _, metadata = self.artifacts()
        self.assertEqual((metadata['status'], metadata['failure_kind']), ('failed', 'startup'))
        self.cleanup.assert_not_called()

if __name__ == '__main__':
    unittest.main()

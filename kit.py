#!/usr/bin/env python3
"""Build, launch and benchmark Qwen4 on two Ubuntu laptops."""
import argparse
import csv
import json
import os
import platform
import shlex
import socket
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

import coffee_runtime
import gpu_resources

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'llama.cpp'
REPO = 'ggml-org/Qwen4-35B-A3B-GGUF'
PROFILES = {
    'coffee-lake-cpu': (False, 6, 12, 0),
    'coffee-lake-hybrid': (True, 6, 12, 99),
    'alder-lake-cpu': (False, 4, 12, 0),
}

PRESETS = {
    'coffee-general': ('Q2_K', 0),
    'coffee-performance': ('Q2_K', 1),
    'coffee-higher-precision': ('Q4_K_M', 1),
}


def run(command, **kwargs):
    """Print and execute a command without a shell."""
    print(shlex.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def capture(command):
    """Collect optional diagnostics without stopping the benchmark."""
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=10).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)


def binary(profile):
    """Select the CPU or CUDA build directory."""
    backend = 'cuda' if PROFILES[profile][0] else 'cpu'
    return SOURCE / f'build-{backend}' / 'bin' / 'llama-server'


def build(args):
    """Clone and compile the requested backend at a recorded revision."""
    compatibility = getattr(args, 'cuda_compat', False)
    fresh = not SOURCE.exists()
    if fresh:
        run(['git', 'clone', 'https://github.com/ggml-org/llama.cpp.git', SOURCE])
    if compatibility:
        if fresh:
            run(['git', '-C', SOURCE, 'checkout', coffee_runtime.RUNTIME_REVISION])
        outcome = coffee_runtime.apply_cuda_compatibility(SOURCE)
        print(f'Coffee Lake CUDA compatibility patch: {outcome}', flush=True)
    elif args.revision:
        run(['git', '-C', SOURCE, 'checkout', args.revision])
    backends = ['cpu', 'cuda'] if args.machine == 'coffee-lake' else ['cpu']
    for backend in backends:
        command = ['cmake', '-S', SOURCE, '-B', SOURCE / f'build-{backend}',
                   '-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=ON',
                   f'-DGGML_CUDA={"ON" if backend == "cuda" else "OFF"}']
        if backend == 'cuda':
            command.append('-DCMAKE_CUDA_ARCHITECTURES=75')
        run(command)
        run(['cmake', '--build', SOURCE / f'build-{backend}', '-j', str(args.jobs)])
    print('Runtime revision:', capture(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']))


def server_command(args):
    """Use the same model and context with hardware-specific placement."""
    gpu, threads, batch_threads, layers = PROFILES[args.profile]
    executable = binary(args.profile)
    if not executable.is_file():
        raise RuntimeError(f'Missing {executable}; run build first.')
    # Split GGUF loading derives sibling names from the numbered first shard path.
    model_args = ['-m', str(Path(args.model).expanduser().absolute())] if args.model else ['-hf', f'{REPO}:{args.quant}']
    command = [str(executable), *model_args, '--host', '127.0.0.1',
               '--port', str(args.port), '-ngl', str(layers),
               '-t', str(args.threads or threads), '-tb', str(batch_threads),
               '-c', str(args.context), '-b', '256', '-ub', '128', '-np', '1',
               '--no-mmproj', '--load-mode', 'mmap', '--lazy-mode', 'on',
               '-ot', 'per_layer_token_embd=CPU', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0']
    if gpu:
        static_blocks = getattr(args, 'static_gpu_moe_layers', 0)
        if static_blocks:
            blocks = coffee_runtime.pilot_block_count(args.model)
            command += ['--n-cpu-moe', str(blocks - static_blocks)]
        else:
            command += ['--cpu-moe']
        if args.expert_cache:
            command += ['--moe-cache-mib', str(args.expert_cache),
                        '--moe-cache-cpu-share', str(getattr(args, 'expert_cpu_share', 0.9))]
    return command


def hybrid_preflight(args, command):
    """Verify optional controls against the selected runtime before loading a model."""
    flags = {'--n-cpu-moe', '--moe-cache-mib', '--moe-cache-cpu-share'}.intersection(command)
    if flags:
        try:
            options = gpu_resources.query([str(command[0]), '--help']).split()
        except (OSError, subprocess.SubprocessError) as error:
            raise gpu_resources.ResourceError(
                'runtime_capability', f'Unable to verify CUDA runtime options: {error}') from error
        missing = flags.difference(options)
        if missing:
            raise gpu_resources.ResourceError(
                'runtime_capability', 'Unsupported CUDA runtime flags: ' + ', '.join(sorted(missing)))
    return gpu_resources.preflight(
        command[0], getattr(args, 'min_gpu_free_mib', 0), args.expert_cache)


def failure_kind(error, phase, log_path, gpu):
    if isinstance(error, KeyboardInterrupt):
        return 'interrupted'
    if isinstance(error, gpu_resources.ResourceError):
        return error.kind
    if gpu:
        with log_path.open('rb') as log:
            log.seek(max(0, log_path.stat().st_size - 131072))
            tail = log.read().lower()
        if (b'cudaerrormemoryallocation' in tail or b'cudamalloc failed: out of memory' in tail
                or (b'out of memory' in tail and b'ggml_backend_cuda' in tail)):
            return 'gpu_oom'
    if phase == 'request' and isinstance(error, json.JSONDecodeError):
        return 'runtime_response'
    if phase == 'request' and isinstance(error, (URLError, TimeoutError, ConnectionError)):
        return 'transport'
    return phase


def api(port, endpoint, payload=None, timeout=600):
    """Call the local server using only the Python standard library."""
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(f'http://127.0.0.1:{port}/{endpoint}', data=body,
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_ready(process, port, timeout):
    """Wait for model loading while checking for early server failure."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Server exited with code {process.returncode}; inspect server.log.')
        try:
            if api(port, 'health', timeout=2).get('status') == 'ok':
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError('Server readiness timeout; inspect server.log.')


def memory_sample(pid):
    """Read Linux process peak RSS and current system memory availability."""
    fields = {}
    for path, keys in [(Path(f'/proc/{pid}/status'), ['VmHWM', 'VmRSS']),
                       (Path('/proc/meminfo'), ['MemAvailable', 'SwapFree'])]:
        for line in path.read_text().splitlines():
            key, _, value = line.partition(':')
            if key in keys:
                fields[key + '_MiB'] = round(int(value.split()[0]) / 1024, 1)
    return fields


def write_json(path, value):
    """Save structured data with readable indentation."""
    path.write_text(json.dumps(value, indent=4) + '\n')


def select_port(requested_port):
    """Check an explicit port or let Linux choose a free TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        # Permit reuse of compatible TIME_WAIT connections, not listeners.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(('127.0.0.1', requested_port))
            probe.listen(1)
        except OSError as error:
            raise RuntimeError(
                f'Cannot bind localhost port {requested_port}: {error}. '
                'Use --port 0 to select a free port automatically.'
            ) from error
        return probe.getsockname()[1]


def stop_server(process):
    """Terminate and reap only the server started by this benchmark."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=15)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        process.kill()
        process.wait()


def benchmark(args):
    """Launch an isolated server, measure repeated requests and retain raw results."""
    if args.context < 2048 or args.repeats < 1:
        raise ValueError('Use context >= 2048 and repeats >= 1.')
    args.port = select_port(args.port)
    print(f'Benchmark endpoint: http://127.0.0.1:{args.port}', flush=True)
    command = server_command(args)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = ROOT / 'results' / f'{stamp}-{args.profile}'
    folder.mkdir(parents=True)
    gpu = PROFILES[args.profile][0]
    warmups = getattr(args, 'workload_warmup', 0)
    max_temp = getattr(args, 'max_gpu_temp', 0)
    max_vram = getattr(args, 'max_gpu_vram_mib', 0)
    metadata = {'profile': args.profile, 'quant': args.quant if not args.model else 'custom',
                'context': args.context, 'port': args.port, 'command': command, 'hostname': socket.gethostname(),
                'platform': platform.platform(), 'revision': capture(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']),
                'cpu': capture(['lscpu']), 'memory': capture(['free', '-h']),
                'gpu': capture(['nvidia-smi']), 'storage': capture(['lsblk', '-o', 'NAME,SIZE,ROTA,MODEL']),
                'started_utc': stamp, 'status': 'running'}
    if gpu:
        metadata['gpu_configuration'] = {
            'preset': getattr(args, 'preset', None), 'expert_cache_mib': args.expert_cache,
            'expert_cpu_share': getattr(args, 'expert_cpu_share', 0.9) if args.expert_cache else None,
            'static_gpu_moe_layers': getattr(args, 'static_gpu_moe_layers', 0),
            'max_temp_c': max_temp, 'max_vram_mib': max_vram,
        }
    if warmups:
        metadata.update(workload_warmup=warmups, workload_warmups=[])
    write_json(folder / 'metadata.json', metadata)
    rows = []

    def checkpoint():
        if max_temp or max_vram:
            devices = metadata['gpu_preflight']['cuda_devices']
            metadata['last_gpu_checkpoint'] = gpu_resources.check_limits(devices, max_temp, max_vram)
    print('Results:', folder, flush=True)
    with (folder / 'server.log').open('w') as log:
        process = None
        phase = 'startup'
        try:
            if gpu:
                metadata['gpu_preflight'] = hybrid_preflight(args, command)
                checkpoint()
                write_json(folder / 'metadata.json', metadata)
            # The parent handles Ctrl+C and owns the server cleanup.
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            start = time.monotonic()
            wait_ready(process, args.port, args.startup_timeout)
            metadata['startup_seconds'] = round(time.monotonic() - start, 2)
            checkpoint()
            # Warm up once; exclude this request from the measured samples.
            phase = 'request'
            api(args.port, 'completion', {'prompt': 'Explain Linux briefly.', 'n_predict': 16, 'cache_prompt': False})
            checkpoint()
            for name, count in [('short', 32), ('long', 180)]:
                prompt = ('Linux manages processes, memory, files and devices. ' * count
                          + '\nExplain the design of a reliable task scheduler in Python.')
                payload = {'prompt': prompt, 'n_predict': 128, 'temperature': 0,
                           'seed': 42, 'cache_prompt': False, 'ignore_eos': True,
                           'stream': False}
                for repeat in range(1, warmups + 1):
                    phase = 'request'
                    start = time.monotonic()
                    api(args.port, 'completion', payload.copy())
                    metadata['workload_warmups'].append({
                        'workload': name, 'repeat': repeat,
                        'wall_seconds': round(time.monotonic() - start, 3),
                    })
                    checkpoint()
                for repeat in range(1, args.repeats + 1):
                    phase = 'request'
                    start = time.monotonic()
                    response = api(args.port, 'completion', payload)
                    elapsed = time.monotonic() - start
                    phase = 'runtime_response'
                    write_json(folder / f'{name}-{repeat}.json', response)
                    timing = response['timings']
                    row = {'workload': name, 'repeat': repeat,
                           'prompt_tokens': timing['prompt_n'], 'generated_tokens': timing['predicted_n'],
                           'prefill_tok_s': timing['prompt_per_second'], 'decode_tok_s': timing['predicted_per_second'],
                           'wall_seconds': round(elapsed, 3), **memory_sample(process.pid)}
                    rows.append(row)
                    with (folder / 'samples.csv').open('w', newline='') as file:
                        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(rows)
                    print(row, flush=True)
                    checkpoint()
                    (folder / f'{name}-{repeat}-gpu.txt').write_text(capture(['nvidia-smi']) + '\n')
            metadata['status'] = 'complete'
        except BaseException as error:
            metadata['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
            metadata['error'] = str(error) or type(error).__name__
            metadata['failure_kind'] = failure_kind(error, phase, folder / 'server.log', gpu)
            if isinstance(error, gpu_resources.ResourceError) and error.state is not None:
                metadata['gpu_failure_state'] = error.state
            if metadata['failure_kind'] == 'gpu_oom':
                print('GPU allocation failed; inspect server.log and the recorded preflight.', flush=True)
            raise
        finally:
            try:
                if process is not None:
                    stop_server(process)
            finally:
                write_json(folder / 'metadata.json', metadata)
            summary = []
            for name in ('short', 'long'):
                group = [row for row in rows if row['workload'] == name]
                if group:
                    summary.append({'workload': name, 'samples': len(group),
                                    'median_prefill_tok_s': statistics.median(row['prefill_tok_s'] for row in group),
                                    'median_decode_tok_s': statistics.median(row['decode_tok_s'] for row in group)})
            write_json(folder / 'summary.json', summary)


def parse_args(argv=None):
    """Resolve explicit settings before preset values and legacy defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    setup = commands.add_parser('build')
    setup.add_argument('--machine', choices=['coffee-lake', 'alder-lake'], required=True)
    setup.add_argument('--revision')
    setup.add_argument('--jobs', type=int, default=4)
    setup.add_argument('--cuda-compat', action='store_true',
                       help='Apply the captured Coffee Lake patch at the exact pinned revision.')
    for action in ('serve', 'bench'):
        sub = commands.add_parser(action)
        sub.add_argument('--profile', choices=PROFILES)
        sub.add_argument('--preset', choices=PRESETS, help='Opt-in Coffee Lake hybrid settings.')
        sub.add_argument('--quant', choices=['Q2_K', 'Q4_K_M'])
        sub.add_argument('--model', help='Local GGUF path; use the first shard for split models.')
        sub.add_argument('--context', type=int)
        sub.add_argument('--threads', type=int)
        sub.add_argument('--expert-cache', type=int, metavar='MIB')
        sub.add_argument('--expert-cpu-share', type=float, metavar='FRACTION')
        sub.add_argument('--static-gpu-moe-layers', type=int, choices=range(7))
        sub.add_argument('--min-gpu-free-mib', type=int, default=0,
                         help='Additional CUDA-visible free-memory lower bound.')
        sub.add_argument(
            '--port', type=int, default=0 if action == 'bench' else 8080,
            help='TCP port; bench defaults to 0 (automatic), serve to 8080.',
        )
        sub.add_argument('--repeats', type=int, default=3)
        sub.add_argument('--startup-timeout', type=int, default=7200)
        if action == 'bench':
            sub.add_argument('--workload-warmup', type=int, choices=range(3), default=0)
            sub.add_argument('--max-gpu-temp', type=float, metavar='CELSIUS',
                             help='Stop at or above this sampled temperature; 0 disables it.')
            sub.add_argument('--max-gpu-vram-mib', type=int,
                             help='Stop at or above this sampled VRAM usage; 0 disables it.')

    args = parser.parse_args(argv)
    if args.action == 'build':
        if args.cuda_compat and args.machine != 'coffee-lake':
            parser.error('--cuda-compat requires --machine coffee-lake.')
        if args.cuda_compat and args.revision not in (None, coffee_runtime.RUNTIME_REVISION):
            parser.error(f'--cuda-compat requires revision {coffee_runtime.RUNTIME_REVISION}.')
        return args

    if not 0 <= args.port <= 65535:
        parser.error('--port must be between 0 and 65535.')
    if args.preset:
        if args.profile not in (None, 'coffee-lake-hybrid'):
            parser.error('--preset requires the coffee-lake-hybrid profile.')
        args.profile = 'coffee-lake-hybrid'
    elif args.profile is None:
        parser.error('Specify --profile or --preset.')
    gpu = PROFILES[args.profile][0]
    defaults = dict(quant='Q2_K', context=4096, expert_cache=0, expert_cpu_share=0.9,
                    static_gpu_moe_layers=0)
    if args.preset:
        quant, static_layers = PRESETS[args.preset]
        defaults.update(quant=quant, threads=6, context=32768, expert_cache=3072,
                        expert_cpu_share=0.0, static_gpu_moe_layers=static_layers)
    if not gpu and (args.expert_cache or args.expert_cpu_share is not None
                    or args.static_gpu_moe_layers or args.min_gpu_free_mib
                    or getattr(args, 'max_gpu_temp', 0) or getattr(args, 'max_gpu_vram_mib', 0)):
        parser.error('GPU resource and expert options require a hybrid profile.')
    if args.action == 'bench':
        defaults.update(max_gpu_temp=85 if args.preset else 0,
                        max_gpu_vram_mib=7680 if args.preset else 0)
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.expert_cache < 0 or args.min_gpu_free_mib < 0:
        parser.error('GPU memory options must be nonnegative.')
    if not 0 <= args.expert_cpu_share <= 1:
        parser.error('--expert-cpu-share must be a finite fraction from 0 through 1.')
    if args.static_gpu_moe_layers and not args.model:
        parser.error('Static GPU placement requires --model with the validated first GGUF shard.')
    if args.action == 'bench' and (not 0 <= args.max_gpu_temp < float('inf')
                                  or args.max_gpu_vram_mib < 0):
        parser.error('GPU limits must be finite and nonnegative.')
    return args


def main():
    """Expose explicit setup, serve and benchmark commands."""
    args = parse_args()
    if args.action == 'serve' and args.port == 0:
        args.port = select_port(0)
        print(f'Server endpoint: http://127.0.0.1:{args.port}', flush=True)
    if args.action == 'build':
        build(args)
    elif args.action == 'serve':
        command = server_command(args)
        if PROFILES[args.profile][0]:
            hybrid_preflight(args, command)
        run(command)
    else:
        benchmark(args)


if __name__ == '__main__':
    main()

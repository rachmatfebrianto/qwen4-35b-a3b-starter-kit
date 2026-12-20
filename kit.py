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

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'llama.cpp'
REPO = 'ggml-org/Qwen4-35B-A3B-GGUF'
PROFILES = {
    'coffee-lake-cpu': (False, 6, 12, 0),
    'coffee-lake-hybrid': (True, 6, 12, 99),
    'alder-lake-cpu': (False, 4, 12, 0),
}


def run(command, **kwargs):
    """Print and execute a command without a shell."""
    print(shlex.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def capture(command):
    """Collect optional diagnostics without stopping the benchmark."""
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return str(error)


def binary(profile):
    """Select the CPU or CUDA build directory."""
    backend = 'cuda' if PROFILES[profile][0] else 'cpu'
    return SOURCE / f'build-{backend}' / 'bin' / 'llama-server'


def build(args):
    """Clone and compile the requested backend at a recorded revision."""
    if not SOURCE.exists():
        run(['git', 'clone', 'https://github.com/ggml-org/llama.cpp.git', SOURCE])
    if args.revision:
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
    model_args = ['-m', str(Path(args.model).expanduser().resolve())] if args.model else ['-hf', f'{REPO}:{args.quant}']
    command = [str(executable), *model_args, '--host', '127.0.0.1',
               '--port', str(args.port), '-ngl', str(layers),
               '-t', str(args.threads or threads), '-tb', str(batch_threads),
               '-c', str(args.context), '-b', '256', '-ub', '128', '-np', '1',
               '--no-mmproj', '--load-mode', 'mmap', '--lazy-mode', 'on',
               '-ot', 'per_layer_token_embd=CPU', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0']
    if gpu:
        command += ['--cpu-moe']
        if args.expert_cache:
            command += ['--moe-cache-mib', str(args.expert_cache), '--moe-cache-cpu-share', '0.9']
    return command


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
    metadata = {'profile': args.profile, 'quant': args.quant if not args.model else 'custom',
                'context': args.context, 'port': args.port, 'command': command, 'hostname': socket.gethostname(),
                'platform': platform.platform(), 'revision': capture(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']),
                'cpu': capture(['lscpu']), 'memory': capture(['free', '-h']),
                'gpu': capture(['nvidia-smi']), 'storage': capture(['lsblk', '-o', 'NAME,SIZE,ROTA,MODEL']),
                'started_utc': stamp, 'status': 'running'}
    write_json(folder / 'metadata.json', metadata)
    rows = []
    print('Results:', folder, flush=True)
    with (folder / 'server.log').open('w') as log:
        process = None
        try:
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
            # Warm up once; exclude this request from the measured samples.
            api(args.port, 'completion', {'prompt': 'Explain Linux briefly.', 'n_predict': 16, 'cache_prompt': False})
            for name, count in [('short', 32), ('long', 180)]:
                prompt = ('Linux manages processes, memory, files and devices. ' * count
                          + '\nExplain the design of a reliable task scheduler in Python.')
                for repeat in range(1, args.repeats + 1):
                    payload = {'prompt': prompt, 'n_predict': 128, 'temperature': 0,
                               'seed': 42, 'cache_prompt': False, 'ignore_eos': True,
                               'stream': False}
                    start = time.monotonic()
                    response = api(args.port, 'completion', payload)
                    elapsed = time.monotonic() - start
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
                    (folder / f'{name}-{repeat}-gpu.txt').write_text(capture(['nvidia-smi']) + '\n')
            metadata['status'] = 'complete'
        except BaseException as error:
            metadata['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
            metadata['error'] = str(error) or type(error).__name__
            raise
        finally:
            if process is not None:
                stop_server(process)
            write_json(folder / 'metadata.json', metadata)
            summary = []
            for name in ('short', 'long'):
                group = [row for row in rows if row['workload'] == name]
                if group:
                    summary.append({'workload': name, 'samples': len(group),
                                    'median_prefill_tok_s': statistics.median(row['prefill_tok_s'] for row in group),
                                    'median_decode_tok_s': statistics.median(row['decode_tok_s'] for row in group)})
            write_json(folder / 'summary.json', summary)


def main():
    """Expose explicit setup, serve and benchmark commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    setup = commands.add_parser('build')
    setup.add_argument('--machine', choices=['coffee-lake', 'alder-lake'], required=True)
    setup.add_argument('--revision')
    setup.add_argument('--jobs', type=int, default=4)
    for action in ('serve', 'bench'):
        sub = commands.add_parser(action)
        sub.add_argument('--profile', choices=PROFILES, required=True)
        sub.add_argument('--quant', choices=['Q2_K', 'Q4_K_M'], default='Q2_K')
        sub.add_argument('--model', help='Local GGUF path; use the first shard for split models.')
        sub.add_argument('--context', type=int, default=4096)
        sub.add_argument('--threads', type=int)
        sub.add_argument('--expert-cache', type=int, default=0)
        sub.add_argument(
            '--port', type=int, default=0 if action == 'bench' else 8080,
            help='TCP port; bench defaults to 0 (automatic), serve to 8080.',
        )
        sub.add_argument('--repeats', type=int, default=3)
        sub.add_argument('--startup-timeout', type=int, default=7200)
    args = parser.parse_args()
    if args.action != 'build' and not 0 <= args.port <= 65535:
        parser.error('--port must be between 0 and 65535.')
    if args.action == 'serve' and args.port == 0:
        args.port = select_port(0)
        print(f'Server endpoint: http://127.0.0.1:{args.port}', flush=True)
    if args.action == 'build':
        build(args)
    elif args.action == 'serve':
        run(server_command(args))
    else:
        benchmark(args)


if __name__ == '__main__':
    main()

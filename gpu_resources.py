"""Read-only CUDA preflight and benchmark checkpoints for the single-GPU pilot."""

import csv
import json
import re
import subprocess


class ResourceError(RuntimeError):
    def __init__(self, kind, message, state=None):
        super().__init__(message)
        self.kind = kind
        self.state = state


def query(command):
    result = subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=10,
        errors='replace',
    )
    return result.stdout + '\n' + result.stderr


def smi_rows(kind, fields):
    try:
        output = query(['nvidia-smi', f'--query-{kind}={",".join(fields)}',
                        '--format=csv,noheader,nounits'])
        rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
        if any(len(row) != len(fields) for row in rows if row):
            raise ValueError('unexpected NVIDIA CSV columns')
        return [dict(zip(fields, row)) for row in rows if row], None
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return [], str(error) or type(error).__name__


def metric(value):
    value = value.strip()
    return int(value) if value.isascii() and value.isdecimal() else None


def temperature_celsius(value):
    try:
        temperature = float(value)
    except ValueError:
        return None
    return temperature if 0 <= temperature < float('inf') else None


def gpu_telemetry():
    fields = ('name', 'memory.total', 'memory.used', 'memory.free', 'temperature.gpu')
    rows, error = smi_rows('gpu', fields)
    gpus = [
        {'name': row['name'], 'total_mib': metric(row['memory.total']),
         'used_mib': metric(row['memory.used']), 'free_mib': metric(row['memory.free']),
         'temperature_c': temperature_celsius(row['temperature.gpu'])}
        for row in rows
    ]
    return gpus, error or (None if rows else 'nvidia-smi returned no GPUs')


def matching_gpu(devices, gpus):
    # CUDA visibility and nvidia-smi ordinals can differ. Only map the single-GPU case.
    if len(devices) == len(gpus) == 1 and devices[0]['name'] == gpus[0]['name']:
        return gpus[0]
    return None


def preflight(executable, min_free_mib, cache_mib):
    """Check runtime visibility and report a lower bound, not a fit prediction."""
    try:
        output = query([str(executable), '--list-devices'])
    except (OSError, subprocess.SubprocessError) as error:
        raise ResourceError('gpu_unavailable', f'Unable to query CUDA devices: {error}') from error
    matches = re.findall(
        r'(?m)^\s*(CUDA\d+):\s*([^\r\n]+?)(?: \((\d+) MiB, (\d+) MiB free\))?\s*$',
        output,
    )
    devices = [
        {'id': name, 'name': label, 'total_mib': int(total) if total else None,
         'free_mib': int(free) if free else None}
        for name, label, total, free in matches
    ]
    if not devices:
        raise ResourceError('gpu_unavailable', 'The selected llama-server reports no CUDA device.')

    gpus, gpu_error = gpu_telemetry()
    processes, process_error = smi_rows('compute-apps',
                                        ('gpu_uuid', 'pid', 'process_name', 'used_gpu_memory'))
    gpu = matching_gpu(devices, gpus)
    free_values = [device['free_mib'] for device in devices]
    free = sum(free_values) if all(value is not None for value in free_values) else None
    if gpu is not None and gpu['free_mib'] is not None:
        free = min(free, gpu['free_mib']) if free is not None else gpu['free_mib']
    required = max(min_free_mib, cache_mib)
    state = {'cuda_devices': devices, 'nvidia_gpus': gpus, 'compute_processes': processes,
             'telemetry_error': gpu_error, 'process_query_error': process_error,
             'visible_free_mib': free, 'requested_min_free_mib': min_free_mib,
             'expert_cache_mib': cache_mib, 'required_lower_bound_mib': required}
    print('GPU preflight: ' + json.dumps(state), flush=True)
    if processes:
        print('GPU compute processes are already present and may contend for VRAM.', flush=True)
    if free is None and required:
        raise ResourceError('telemetry_unavailable',
                            'Cannot verify the configured GPU free-memory lower bound.', state)
    if free is not None and free < required:
        raise ResourceError('insufficient_vram',
                            f'CUDA reports {free} MiB free; at least {required} MiB is required.', state)
    return state


def check_limits(devices, max_temp, max_vram):
    """Sample the pilot GPU with thresholds evaluated at request boundaries."""
    gpus, error = gpu_telemetry()
    gpu = matching_gpu(devices, gpus)
    if gpu is None:
        raise ResourceError('telemetry_unavailable',
                            'GPU limits require one matching CUDA and NVIDIA telemetry device'
                            + (f': {error}' if error else '.'))
    for limit, key, kind, units in (
        (max_temp, 'temperature_c', 'thermal_limit', '°C'),
        (max_vram, 'used_mib', 'vram_limit', 'MiB'),
    ):
        if limit == 0:
            continue
        value = gpu[key]
        if value is None:
            raise ResourceError('telemetry_unavailable', f'GPU metric {key} is unavailable.', gpu)
        if value >= limit:
            raise ResourceError(kind, f'GPU {key} reached {value} {units} (limit {limit} {units}).', gpu)
    return gpu

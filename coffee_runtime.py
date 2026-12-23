"""Revision and model validation for the tested Coffee Lake configuration."""

import struct
import subprocess
from pathlib import Path


RUNTIME_REVISION = '6e57182938fdf4a0a201d12efadef3534b8bed4d'
CUDA_SOURCE = 'ggml/src/ggml-cuda/internal-ops.cu'
CUDA_BLOBS = (
    '62ac0ce14e6d622dbc5ea816027dbe1f172b2fa2',
    'be1b97f2ba2fcb7b3ef3219d2fbecda87e0f8e35',
)
CUDA_PATCH = Path(__file__).resolve().parent / 'patches' / 'coffee-lake-cuda.patch'

# Layout observed in both validated quantizations.
PILOT_METADATA = {
    'general.architecture': 'qwen4exp',
    'general.name': 'Qwen4-35B-A3B',
    'qwen4exp.block_count': 40,
    'qwen4exp.expert_count': 256,
    'qwen4exp.expert_used_count': 8,
}
GGUF_SCALARS = {
    0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
    7: '?', 10: 'Q', 11: 'q', 12: 'd',
}


def git_output(source, *args):
    return subprocess.check_output(['git', '-C', str(source), *args], text=True).strip()


def apply_cuda_compatibility(source):
    """Apply the captured one-file diff only to the exact pinned source."""
    if git_output(source, 'rev-parse', 'HEAD') != RUNTIME_REVISION:
        raise RuntimeError(f'CUDA compatibility requires llama.cpp HEAD {RUNTIME_REVISION}.')
    original, patched = CUDA_BLOBS
    blob = git_output(source, 'hash-object', '--no-filters', '--', CUDA_SOURCE)
    index = git_output(source, 'rev-parse', f':{CUDA_SOURCE}')
    if index != original:
        raise RuntimeError(f'{CUDA_SOURCE} has unexpected staged content. Use a clean checkout.')
    if blob == patched:
        return 'already applied'
    if blob != original:
        raise RuntimeError(f'{CUDA_SOURCE} differs from the captured source. Inspect the local changes.')
    command = ['git', '-C', str(source), '-c', 'core.autocrlf=false', 'apply']
    subprocess.run([*command, '--check', str(CUDA_PATCH)], check=True)
    subprocess.run([*command, str(CUDA_PATCH)], check=True)
    if git_output(source, 'hash-object', '--no-filters', '--', CUDA_SOURCE) != patched:
        raise RuntimeError('CUDA compatibility patch did not produce the expected source.')
    return 'applied'


def pilot_block_count(model):
    """Check the local GGUF metadata before requesting static expert placement."""
    if not model:
        raise ValueError('Static GPU placement requires --model with the validated first GGUF shard.')
    try:
        path = Path(model).expanduser()
        with path.open('rb') as file:
            limit = min(path.stat().st_size, 64 * 1024 * 1024)

            def read(size, *, skip=False):
                if size > limit - file.tell():
                    raise ValueError('truncated or oversized GGUF metadata')
                if skip:
                    file.seek(size, 1)
                    return None
                data = file.read(size)
                if len(data) != size:
                    raise ValueError('truncated GGUF metadata')
                return data

            def number(fmt):
                return struct.unpack('<' + fmt, read(struct.calcsize('<' + fmt)))[0]

            def string(*, skip=False):
                size = number('Q')
                value = read(size, skip=skip)
                return None if skip else value.decode('utf-8')

            if read(4) != b'GGUF' or number('I') != 3:
                raise ValueError('expected a little-endian GGUF v3 file')
            number('Q')  # Tensor count. Only inspect metadata.
            entries = number('Q')
            found = {}
            for _ in range(entries):
                key, kind = string(), number('I')
                if key in PILOT_METADATA:
                    fmt = 'I' if isinstance(PILOT_METADATA[key], int) else None
                    if key in found or kind != (4 if fmt else 8):
                        raise ValueError(f'invalid metadata type or duplicate key for {key}')
                    found[key] = number(fmt) if fmt else string()
                elif kind == 8:
                    string(skip=True)
                elif kind == 9:
                    element, count = number('I'), number('Q')
                    if element == 8:
                        if count > (limit - file.tell()) // 8:
                            raise ValueError('truncated GGUF array')
                        for _ in range(count):
                            string(skip=True)
                    else:
                        read(count * struct.calcsize('<' + GGUF_SCALARS[element]), skip=True)
                else:
                    read(struct.calcsize('<' + GGUF_SCALARS[kind]), skip=True)
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f'Cannot validate static placement GGUF: {error}') from error
    if found != PILOT_METADATA:
        raise ValueError('Static GPU placement requires the validated Qwen4-35B-A3B '
                         'qwen4exp layout (40 blocks, 256 experts, 8 active).')
    return found['qwen4exp.block_count']

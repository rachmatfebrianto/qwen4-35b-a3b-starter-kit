# Coffee Lake CUDA build notes

The original laptop reported RTX 2070 (8 GiB VRAM), CUDA toolkit 12.4 and GCC 13 as the CUDA host compiler. The driver-reported CUDA version is not the same as the installed toolkit version. The initial CPU build succeeded; CUDA compilation then failed inside `internal-ops.cu` with undefined `__builtin_ia32_ldtilecfg` and `__builtin_ia32_sttilecfg` from `amxtileintrin.h`. The later build reached 100% for `llama-bench`, but the exact final source changes have not been captured in this package.

Capture `nvcc --version`, `nvidia-smi`, the host compiler version and CMake configuration; verify compatibility against NVIDIA's documentation and upstream llama.cpp changes. If changing the host compiler, configure a fresh CUDA build directory or clear the CMake cache deliberately. Do not assume the driver version alone fixes compilation.

After resolving the build issue, retry from the llama.cpp checkout:

```bash
set -o pipefail
cmake --build build-cuda --target llama-server llama-bench -j 4 2>&1 | tee build-cuda-retry.log
./build-cuda/bin/llama-server --list-devices
```

Check for an actual CUDA device before attempting hybrid inference. A successful compile is not evidence of a successful GPU inference run. The hybrid profile and optional expert-cache settings remain experimental. If memory is exhausted, reduce context or fall back to the CPU profile. No automatic upstream source patch is included.

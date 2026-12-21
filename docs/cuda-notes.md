# Coffee Lake CUDA build notes

The initial CPU build succeeded. With CUDA toolkit 12.4 and GCC 13 as the CUDA host compiler, the CUDA build failed in `internal-ops.cu` with undefined `__builtin_ia32_ldtilecfg` and `__builtin_ia32_sttilecfg` from `amxtileintrin.h`. A later build reached 100% for `llama-bench`. The local Coffee Lake research subsequently compiled a CUDA-enabled runtime and validated hybrid inference. The final source diff and a reproducible build recipe are still pending integration into this repository. See the [Coffee Lake research status](coffee-lake-research.md).

Capture `nvcc --version`, `nvidia-smi`, the host compiler version, the CMake configuration, and `git status --short` and `git diff` in the runtime checkout. Use `nvcc` to identify the installed toolkit. Check the CUDA release’s supported Linux distribution and host compiler before changing the toolchain. Configure a fresh CUDA build directory when switching compilers so CMake detects the new settings. [NVIDIA CUDA 12.4 Linux installation guide](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-installation-guide-linux/)

In a dedicated checkout, the existing starter-kit entry point builds both runtimes and targets CUDA architecture 75. Reproducing the validated local build requires the research build recipe.

```bash
python3 kit.py build --machine coffee-lake \
    --revision 6e57182938fdf4a0a201d12efadef3534b8bed4d --jobs 4
```

After resolving a CUDA build failure, retry from the llama.cpp checkout using its configured build directory. The CPU build and cached weights can be reused.

```bash
set -o pipefail
cmake --build build-cuda --target llama-server llama-bench -j 4 2>&1 | tee build-cuda-retry.log
./build-cuda/bin/llama-server --list-devices
```

Once the server lists the CUDA device, the existing CLI can exercise the starter profiles from the kit root. Reproducing the validated comparison requires the integrated implementation and benchmark procedure. These commands can download weights unless you supply the same local GGUF to both with `--model`.

```bash
python3 kit.py bench --profile coffee-lake-cpu --quant Q2_K --threads 6
python3 kit.py bench --profile coffee-lake-hybrid --quant Q2_K --threads 6
```

Check the server log for actual GPU placement and confirm that a request completes. If the runtime runs out of memory, reduce context or use the CPU profile. See the [Alder Lake baseline procedure](../README.md#benchmark-the-alder-lake-baseline) for instructions on inspecting samples and comparing runs.

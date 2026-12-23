# Coffee Lake CUDA build notes

The original CUDA 12.4 / GCC 13 attempt failed on AMX intrinsics in `internal-ops.cu`. The captured working Coffee Lake checkout is based on llama.cpp `6e57182938fdf4a0a201d12efadef3534b8bed4d`. Its source diff changes the x86 include from `<immintrin.h>` to `<emmintrin.h>`.

The clean release-validation build used Ubuntu 26.04.1 LTS, CUDA 12.4.131, CMake 4.2.3, GNU 13.4.0 as the explicit CUDA host compiler, and NVIDIA driver 620.73.04 on the RTX 2070. The system CPU compiler was GNU 15.2.0. NVIDIA lists GCC versions through 13.2 for CUDA 12.4 Update 1 on qualified Linux distributions. The tested host and toolchain are an observed working combination for this release. [NVIDIA CUDA 12.4 Linux installation guide](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-installation-guide-linux/)

From a dedicated kit checkout, opt in to the revision-specific patch and both native Release builds. The CUDA build targets architecture 75.

```bash
CUDACXX=/usr/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-13 \
    python3 kit.py build --machine coffee-lake --cuda-compat \
    --revision 6e57182938fdf4a0a201d12efadef3534b8bed4d --jobs 4
```

For a fresh runtime clone, `--cuda-compat` selects the pinned revision. An existing runtime checkout must already be at that exact HEAD. The kit checks the target's Git index and full source blob before applying the patch, detects the exact patched blob on a repeat run, and rejects unexpected target content or revisions. The patch is a working-tree change in the nested runtime. The normal build path and Alder Lake CPU-only build do not apply it.

Capture `nvcc --version`, `nvidia-smi`, the compiler version, CMake settings, and nested runtime Git status. Use a fresh CUDA build directory when switching toolchains. Check devices without loading a model.

```bash
./llama.cpp/build-cuda/bin/llama-server --list-devices
```

Release validation verified the patched source blob and built the CUDA binaries from a clean checkout. All three presets passed bounded inference on the RTX 2070. Follow the [serving and benchmarking guide](coffee-lake-integration.md) for preset settings, memory checks and benchmark limits.

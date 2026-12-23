# Coffee Lake serving and benchmarking

The Ubuntu/Linux kit retains its existing profiles and CPU benchmark commands. The Coffee Lake presets are opt-in settings for the tested RTX 2070 configuration.

| Preset | Quantization | Static GPU expert blocks |
| --- | --- | ---: |
| `coffee-general` | Q2_K | 0 |
| `coffee-performance` | Q2_K | 1 |
| `coffee-higher-precision` | Q4_K_M | 1 |

All three select `coffee-lake-hybrid`, six generation threads, 32,768 allocated context tokens, a 3,072 MiB expert cache and a CPU miss share of 0.0. Start with `coffee-general` on the tested hardware. Explicit flags override preset values, including zero. A legacy hybrid command without a preset retains its original context, threads and disabled cache. With an explicitly enabled cache, the legacy CPU miss share is 0.9.

```bash
python3 kit.py serve --preset coffee-general
python3 kit.py serve --preset coffee-performance --model /path/to/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf
python3 kit.py serve --preset coffee-higher-precision --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
python3 kit.py serve --preset coffee-general --context 8192 --expert-cache 0
```

Static placement requires the first local shard so the kit can validate its little-endian GGUF v3 metadata before launch. Keep the remaining shards alongside it. A numbered symlink in a native Hugging Face snapshot directory works with `--model`. Use the preset's named quantization for the local file. As with the existing `--model` behavior, the local file controls the loaded quantization. Validation checks the `qwen4exp` architecture, model name, 40 blocks, 256 experts and eight active experts. Static placement asks the runtime to keep the first `40 - N` blocks' expert weights on the CPU. Zero static blocks keeps all expert weights on the CPU while allowing dynamic GPU caching. Confirm actual placement in the server log.

Use `--expert-cache MIB` to size the dynamic cache and `--expert-cpu-share FRACTION` for the fraction of misses handled by the CPU after the cache fills. The fraction accepts 0 through 1 and takes effect only with a positive cache. `--static-gpu-moe-layers` accepts 0 through 6 for the pilot. CPU profiles reject active GPU cache, placement and resource settings.

## GPU preflight and benchmark limits

Hybrid startup probes the selected binary for CUDA devices and, when needed, verifies its expert flags. The preflight reports runtime-visible VRAM, NVIDIA telemetry when available, and compute processes that may contend for memory. It does not terminate other processes. The cache budget and `--min-gpu-free-mib` define a lower bound, using the higher value. An insufficient measurement or an unmeasurable positive requirement stops startup. Actual allocations also depend on the model, context, KV cache and runtime buffers. Free VRAM can change during startup.

Preset benchmarks enable the historical Coffee Lake stop thresholds of **85 °C** and **7,680 MiB total used VRAM**. These are experimental thresholds for this configuration. Legacy benchmarks can enable either threshold explicitly. `--max-gpu-temp` and `--max-gpu-vram-mib` override the values, with zero explicitly disabling that check. Active guards require one unambiguously matched runtime and NVIDIA telemetry device and the requested metrics.

```bash
python3 kit.py bench --preset coffee-general --workload-warmup 1 \
    --min-gpu-free-mib 4096 --max-gpu-temp 85 --max-gpu-vram-mib 7680
```

Checks occur before launch, after readiness, and after every startup warmup, workload warmup and measured request. The guard accepts fractional NVIDIA temperature readings. The interval is one backend call, not a fixed polling period. GPU queries time out after ten seconds. A long request can exceed a threshold before the next checkpoint. The kit saves a completed sample before checking thresholds, retains partial artifacts and cleans up its own server. Benchmark metadata distinguishes insufficient VRAM, missing telemetry, GPU allocation failures reported by the server, thermal/VRAM limits, startup failures, transport errors and missing or invalid runtime responses. Performance runs do not grade model answers.

The global startup warmup remains in place. `--workload-warmup 0|1|2` adds warmups before each short or long workload and records them separately from samples and throughput summaries. Mixed workload, long-context, chat quality and thermal recovery drivers remain separate research utilities.

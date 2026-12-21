# Coffee Lake research for v1.3.0

Coffee Lake uses the same Qwen4-35B-A3B pilot as the Alder Lake CPU baseline. The immediate goal is to measure when a CPU/CUDA split helps on an 8 GB GPU and account for the costs in CPU work, memory and transfers.

| Component | Research configuration |
| --- | --- |
| Laptop | MSI GL65 Leopard |
| CPU | Intel Core i7-9750H, 6 cores and 12 threads |
| System memory | 32 GB RAM |
| GPU | NVIDIA GeForce RTX 2070, 8 GB VRAM, CUDA architecture 75 |
| OS | Ubuntu Linux |
| llama.cpp base revision | [`6e57182938fdf4a0a201d12efadef3534b8bed4d`](https://github.com/ggml-org/llama.cpp/commit/6e57182938fdf4a0a201d12efadef3534b8bed4d) |

## Completed work

- The Coffee Lake CPU runtime built successfully. An initial CUDA build with toolkit 12.4 and GCC 13 failed on AMX intrinsics. A later build reached 100% for `llama-bench`. The exact source diff and a reproducible build procedure still need to be captured. See the [CUDA notes](cuda-notes.md).
- The existing CLI provides `coffee-lake-cpu` and `coffee-lake-hybrid`, both defaulting to six generation threads and twelve batch threads. The hybrid profile requests GPU layer offload with `-ngl 99` and uses `--cpu-moe` for expert weights. The optional `--expert-cache` passes a GPU cache budget in MiB and a fixed CPU miss share of 0.9. These are existing profile settings. Device placement and inference performance still need validation.

## Ongoing experiments

| Work | Evidence to capture |
| --- | --- |
| CPU and CUDA hybrid inference | Verify the CUDA device and actual tensor placement in the server log. Run the CPU and hybrid profiles with the same GGUF, requests and generation settings. Use cache-disabled hybrid as the first hybrid baseline. |
| Thread and quantization optimization | Compare generation thread counts and Q2_K against Q4_K_M where memory permits. Record batch settings, actual token counts, prefill and decode throughput, latency and restart-to-restart variation. |
| Dynamic MoE expert caching | Measure cache budgets against the disabled baseline under the same workload. Record VRAM headroom and capture cache hit, miss and transfer counts if the runtime supplies them. |
| CPU share of MoE cache misses | Evaluate the fraction of misses computed on the host after the expert cache fills. The wrapper currently fixes the share at 0.9. Record any runtime-level overrides and separately label hardware performance counter measurements if collected. |
| Memory, swap and I/O diagnostics | Correlate startup and per-request timings with RSS, available RAM, GPU memory, swap activity, major faults and disk I/O. Record whether the process, filesystem page cache and expert cache are cold or warm. |

## Planned validation

- **Workload-aware warmup.** Compare the current single warmup request against a representative warmup sequence. Record warmup time separately and measure the first request and steady-state requests.
- **Mixed workloads.** Define and record the order, prompt lengths and generation budgets for short and long requests. Compare throughput and latency by workload with the single-workload controls.
- **Partial static GPU expert placement.** Compare a documented subset of resident experts with CPU expert placement and dynamic caching under a comparable VRAM budget. Verify actual residency and available headroom.
- **Long-context input.** Count prompt tokens actually processed at each target length. Reserve room for generation, check for truncation and record whether the run completes. The Alder Lake context allocation sweep used a fixed prompt set.
- **Output quality.** Use versioned prompts and reference answers or a scoring rubric. Preserve sampling parameters and compare quality across quantizations and placement modes independently of speed.

## Evidence required for integration

1. A clean build recipe tied to the upstream revision, driver, CUDA toolkit, host compiler and CMake flags, plus the exact local diff if a build required one.
2. A device and model smoke run showing real CUDA placement and a completed request, followed by repeated CPU, hybrid and cache comparisons with attributable run IDs and model shard checksums.
3. Recorded outcomes for warmup, mixed workloads, long-context input and quality. Record the disposition of planned placement changes before choosing release defaults.
4. A review of public artifacts and redistribution terms before publishing evidence or preparing the v1.3.0 version and tag.

## Sharing research data

Store raw runs and diagnostics in the ignored output directories. Put reviewed data under `data/curated/` with its provenance, benchmark revision, units and any redistribution terms. Remove private prompts and responses, hostnames, local paths and credentials before sharing. The repository currently contains no Coffee Lake benchmark dataset.

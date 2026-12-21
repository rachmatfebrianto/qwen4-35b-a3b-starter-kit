# Coffee Lake research for v1.3.0

Coffee Lake uses the same Qwen4-35B-A3B pilot as the Alder Lake CPU baseline. The local research measures when a CPU/CUDA split helps on an 8 GB GPU and accounts for the costs in CPU work, memory and transfers.

| Component | Research configuration |
| --- | --- |
| Laptop | MSI GL65 Leopard |
| CPU | Intel Core i7-9750H, 6 cores and 12 threads |
| System memory | 32 GB RAM |
| GPU | NVIDIA GeForce RTX 2070, 8 GB VRAM, CUDA architecture 75 |
| OS | Ubuntu Linux |
| llama.cpp base revision | [`6e57182938fdf4a0a201d12efadef3534b8bed4d`](https://github.com/ggml-org/llama.cpp/commit/6e57182938fdf4a0a201d12efadef3534b8bed4d) |

## Completed local research

The Coffee Lake research environment successfully compiled CUDA-enabled llama.cpp and ran both CPU-only and CPU/CUDA hybrid inference. The following experiments were conducted on that system.

- Thread scaling and quantization benchmarks, 32K context allocation, and performance stability investigation.
- Dynamic MoE expert caching and optimization of the CPU share of MoE cache misses. This share controls how many misses the host computes once the GPU expert cache fills.
- Linux memory, swap and I/O diagnostics, and controlled OS tuning.
- Workload-aware warmup and mixed-workload benchmarking.
- GGUF architecture and expert tensor inspection, and smoke tests for partial static GPU expert placement.

## Public repository integration

The public branch contains the existing `coffee-lake-cpu` and `coffee-lake-hybrid` starter profiles. Both default to six generation threads and twelve batch threads. The hybrid profile requests GPU layer offload with `-ngl 99` and uses `--cpu-moe`. The optional `--expert-cache` sets a GPU cache budget in MiB and a fixed CPU miss share of 0.9. The validated research implementation, build recipe and supporting evidence are pending integration. See the [CUDA build notes](cuda-notes.md) for the recorded compiler issue.

## Remaining validation

| Work | Completion criteria |
| --- | --- |
| Full static and dynamic expert placement benchmark | Compare CPU expert residency, dynamic caching and partial static placement under a comparable VRAM budget. Record actual placement, headroom, and cache and transfer metrics where available. |
| Final mixed-workload validation | Document request ordering, warmup and prompt and generation budgets. Repeat the workload and report prefill, decode and latency by request class. |
| Actual long-context validation | Record the prompt tokens processed and space reserved for generation. Confirm whether the input was truncated and the run completed. The completed 32K test exercised context allocation. |
| Model output quality evaluation | Use versioned prompts and reference answers or a rubric. Record sampling parameters and compare quality across quantizations and placement modes independently of speed. |

## Evidence required for integration

1. Record the upstream revision, driver, CUDA toolkit, host compiler, build flags and any exact local source diff needed for a clean build.
2. Integrate the validated Coffee Lake implementation and document the benchmark protocol. Review evidence with attributable run IDs, model shard checksums and the settings needed to compare CPU, hybrid and cache configurations.
3. Complete the remaining validation and test release-candidate reproducibility from a clean Linux checkout. Keep the Alder Lake reproduction path available.
4. Review public artifacts and redistribution terms before publishing results or preparing the v1.3.0 release.

## Sharing research data

Store raw runs and diagnostics in the ignored output directories. Put reviewed data under `data/curated/` with its provenance, benchmark revision, units and any redistribution terms. Remove private prompts and responses, hostnames, local paths and credentials before sharing. The repository currently contains no Coffee Lake benchmark dataset.

# Changelog

## 1.3.0 — Coffee Lake

- Add Linux CUDA hybrid inference with an opt-in compatibility patch for the pinned llama.cpp revision and three Coffee Lake presets with explicit CLI overrides.
- Add dynamic expert-cache sizing, expert CPU-share configuration and architecture-checked static GPU expert placement.
- Add workload-specific warmup, GPU memory preflight and request-boundary thermal and VRAM guards.
- Preserve numbered split-GGUF paths through Hugging Face cache symlinks and accept fractional NVIDIA temperature readings.
- Add twelve reproducible curated datasets, the curation script and the historical quality methodology.
- Validate clean CPU and CUDA builds and bounded inference on Alder Lake and Coffee Lake. Retain the Alder Lake baseline and document the native Windows occupied-port limitation.

## 1.2.0

- Package the v1.1 port-lifecycle implementation and comparison utility together.
- Add a sequential Alder Lake matrix runner with Q2-only (default), Q4-only and full modes, automatic ports, persistent logs and failure status.
- Document the exact llama.cpp commit used in the Alder Lake article, model cache, measured workload and reproducibility limits.
- Add public-repository ignore rules and CUDA troubleshooting notes. No upstream source patch is applied automatically.
- Keep the original model arguments, workloads and result formats unchanged.

## 1.1

- Automatic benchmark port selection; fixed serve port remains 8080.
- Allow compatible TCP port reuse and reject active listeners on fixed ports.
- Isolate the benchmark server and reap it on normal completion, errors or Ctrl+C.
- Preserve partial results and record interruption status.

## 1.0

- Initial CPU/CUDA build, serve, benchmark and comparison scripts.

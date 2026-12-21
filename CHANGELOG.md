# Changelog

## Unreleased

- Record locally validated Coffee Lake research and the remaining integration and release criteria for v1.3.0.
- Clarify Alder Lake reproduction, benchmarking and troubleshooting.
- Ignore raw research artifacts and define a location for reviewed public datasets.
- Add Linux CI for regression tests, syntax checks and CLI help. Document the native Windows occupied-port regression.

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

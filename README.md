# Qwen4-35B-A3B local inference starter kit

A small, standard-library Python toolkit for reproducing the Alder Lake CPU-only inference experiment by Rachmat Febrianto at [jarcode.com](https://jarcode.com/). Build llama.cpp, launch a local inference server, collect repeated measurements, and export comparable results.

This release packages the port-lifecycle fixes from v1.1 and the sequential benchmark runner. No model weights, compiled binaries, personal logs, or benchmark results are included.

## 1. Requirements

- Linux (the original experiment used Ubuntu on an Intel Alder Lake laptop with 32 GB RAM); Python 3.10+, Git, CMake and a C/C++ compiler.
- Fast local storage and internet access for the initial setup. Allow at least 45 GB free for one quantization or 80 GB for both plus builds; check actual repository sizes and local capacity.
- CUDA is optional. The Coffee Lake hybrid profile targets a Turing GPU (RTX 2070, 8 GB); it is experimental and is not required to reproduce the CPU article.

```bash
sudo apt update
sudo apt install -y git cmake build-essential libcurl4-openssl-dev python3 tmux
free -h
lscpu
df -h .
```

No pip packages are required. The kit does not automatically install drivers, modify swap, or change power settings.

## 2. Build the CPU runtime

From the extracted kit or repository directory:

```bash
python3 kit.py build --machine alder-lake \
    --revision 6e57182938fdf4a0a201d12efadef3534b8bed4d --jobs 4
```

This is the exact llama.cpp revision recorded in the completed Alder Lake benchmark CSV. The build clones upstream if necessary, checks out the revision and compiles a native CPU build. An existing clone is not automatically fetched; fetch the requested revision if missing. Build flags and model architecture support can change in newer revisions. `--jobs` controls build parallelism, not inference threads.

## 3. First benchmark

```bash
python3 kit.py bench --profile alder-lake-cpu \
    --quant Q2_K --threads 4 --context 4096 --port 0 --repeats 3
```

The first invocation can download the GGUF model from `ggml-org/Qwen4-35B-A3B-GGUF`. Subsequent runs reuse the local cache. On the original system the model files were under `~/.cache/huggingface/hub/models--ggml-org--Qwen4-35B-A3B-GGUF/`; cache location depends on runtime configuration. You can supply `--model /absolute/path/to/model.gguf` instead. For a split GGUF, use the first shard and retain all shards in the same directory. Local imports are labeled `custom` in the comparison CSV, so keep track of their exact quantization independently.

Benchmarks select a free localhost port automatically by default. An explicit occupied port is rejected, rather than terminating an unrelated process. There is a small race between selecting the port and starting the server.

## 4. Reproduce the benchmark matrix

Run on AC power with minimal background activity and consistent OS power settings. Start with Q2_K; Q4_K_M can cause significant memory pressure on 32 GB machines. Monitor `vmstat 2`, `free -h`, and temperatures in another terminal. Stop if there is sustained swapping, excessive heat, or other instability.

```bash
# Nine configurations: six thread counts at 4K, plus 8K/16K/32K at 4 threads.
bash benchmark-alder-lake.sh q2

# Six additional Q4_K_M configurations at 4K.
bash benchmark-alder-lake.sh q4

# Or run all 15 configurations from scratch.
bash benchmark-alder-lake.sh all
```

Each run has one warm-up request, three short-prompt requests and three long-prompt requests, generating 128 tokens per measured request. In the article, these prompts contained 333 and 1,813 tokens. The context sweep allocates larger capacity; it does not fill the context with 32K input tokens. The full matrix measures 90 requests, excluding warm-ups. Cooldown defaults to 30 seconds (`COOLDOWN_SECONDS=60` to change it). The script continues after ordinary benchmark failures, records success/failure totals, exports the comparison CSV, and exits nonzero if a benchmark or export failed. Rerunning a mode creates additional result directories; it does not deduplicate or automatically resume individual runs.

For SSH, keep the job in tmux:

```bash
tmux new-session -s qwen-benchmark
# Inside tmux:
bash benchmark-alder-lake.sh q2
```

Detach with Ctrl+B then D; reconnect with `tmux attach -t qwen-benchmark`. A session can disappear when its command exits. Check the persisted logs and exit summary rather than assuming failure.

## 5. Serve the model

```bash
python3 kit.py serve --profile alder-lake-cpu \
    --quant Q2_K --threads 4 --context 4096 --port 8080
```

Open <http://127.0.0.1:8080> or call the OpenAI-compatible API at `/v1`. The server binds to localhost and has no configured API key; use an SSH tunnel for remote access rather than exposing it directly. Stop with Ctrl+C.

```bash
curl http://127.0.0.1:8080/v1/models
```

Use the model ID returned by this endpoint when calling `/v1/chat/completions`.

The original measured CPU configuration uses four generation threads, twelve batch threads, one inference slot, mmap, lazy loading, CPU placement of matching per-layer embeddings, Q8_0 KV cache, Flash Attention and no multimodal projector. The tested quantizations are Q2_K and Q4_K_M. No GPU is used by the CPU profile.

## 6. Results and logs

Each benchmark creates a UTC timestamped directory under `results/` with `metadata.json`, `server.log`, raw completion JSON, `samples.csv`, `summary.json` and GPU diagnostic snapshots where available. `metadata.json` records the exact command, runtime revision, hardware, selected port and completion status. Failed or interrupted runs retain partial results. Peak RSS is cumulative since startup; system memory samples and GPU snapshots are collected after individual requests. Filesystem cache is not cleared between runs.

```bash
ls -lht benchmark-alder-lake-*.log
find results -name server.log | sort
python3 compare.py results --output comparison-alder-lake.csv
```

The exporter includes only completed runs and does not silently average unlike configurations. It exports median prefill/decode throughput and sample count. Use `samples.csv` for request latency and memory. For fair comparisons, hold the model files, runtime revision, parameters and hardware environment constant. The default Hugging Face lookup does not pin model weights; preserve the exact model revision and checksums separately if strict reproducibility is required. Benchmark timings do not measure answer quality.

The logs may contain hostnames, paths, machine details and model responses. Review before sharing. `.gitignore` excludes generated results by default.

## 7. Optional Coffee Lake / CUDA profile

Install a compatible NVIDIA driver, CUDA development toolkit and host compiler for your Linux distribution. Verify `nvidia-smi` and `nvcc --version` first. See the [CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/). The kit targets CUDA architecture 75; adapt it for other GPUs.

```bash
python3 kit.py build --machine coffee-lake \
    --revision 6e57182938fdf4a0a201d12efadef3534b8bed4d --jobs 4
./llama.cpp/build-cuda/bin/llama-server --list-devices
python3 kit.py bench --profile coffee-lake-cpu --quant Q2_K
python3 kit.py bench --profile coffee-lake-hybrid --quant Q2_K
```

The original Coffee Lake build encountered GCC 13 AMX intrinsic errors while compiling `ggml-cuda/internal-ops.cu` with CUDA 12.4. A later build reached 100%, but the exact final source diff was not captured for this release. If you encounter the same error, investigate the CUDA/host-compiler pairing and upstream changes rather than applying an unverified patch automatically. See `docs/cuda-notes.md`. The CPU build and model downloads do not need to be repeated to retry CUDA compilation. CUDA inference benchmarks are not yet validated on Coffee Lake; the profile is experimental.

## 8. Upgrade and test

For an existing kit installation, back up `kit.py` and replace the scripts and documentation from this package without deleting `llama.cpp/` or `results/`. Existing model caches are unaffected. Unlike the minimal hotfix used during the article experiment, this release rejects an explicitly occupied fixed port; `--port 0` provides the same automatic allocation used in the measured runs.

```bash
python3 -m unittest -v test_kit.py
python3 -m py_compile kit.py compare.py
bash -n benchmark-alder-lake.sh
```

The tests exercise actual localhost sockets and child-process cleanup, plus comparison filtering. They do not download the model or run a full inference workload.

## References

- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Model repository](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
- [llama-server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)

Upstream projects and model weights have their own licenses and terms. This package contains the original experiment wrapper scripts, not upstream source or weights. A redistribution license for the wrapper should be selected by the repository owner before public release.

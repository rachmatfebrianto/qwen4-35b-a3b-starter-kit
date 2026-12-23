# Qwen4-35B-A3B local inference starter kit

This repository uses Qwen4-35B-A3B as a single-model pilot for studying local LLM inference with llama.cpp. The Python scripts build the runtime, start a local server, collect repeated performance measurements and export comparable summaries. Rachmat Febrianto will publish the **LLM Inference Engineering** series on his website. [Rachmat Febrianto](https://rachmat.jarcode.workers.dev/)

- [v1.2.0, Alder Lake](https://github.com/rachmatfebrianto/qwen4-35b-a3b-starter-kit/tree/v1.2.0) is the validated CPU-only baseline.
- v1.3.0, the Coffee Lake release, adds CUDA hybrid inference on Linux with three opt-in serving presets. Release validation covered a clean CPU build on Alder Lake, a clean CUDA build on Coffee Lake, and bounded inference on both systems. [Coffee Lake configuration](docs/coffee-lake-integration.md) · [Historical research](docs/coffee-lake-research.md) · [Curated datasets](data/curated/README.md)

## Install and build

Linux is the supported environment for running and testing the kit. Use Ubuntu or a compatible Linux environment with Python 3.10+, Git, CMake and a C/C++ compiler. The baseline machine had 32 GB of RAM. On a fast local disk, budget roughly 45 GB free for one quantization or 80 GB for both and the builds. Check the current model sizes and available space before starting. The scripts use the Python standard library.

```bash
sudo apt update
sudo apt install -y git cmake build-essential libcurl4-openssl-dev python3 curl tmux
python3 --version
free -h
lscpu
df -h .
```

Check out v1.3.0 from a fresh clone. Substitute `v1.2.0` to reproduce the original Alder Lake release.

```bash
git clone --branch v1.3.0 https://github.com/rachmatfebrianto/qwen4-35b-a3b-starter-kit.git
cd qwen4-35b-a3b-starter-kit
```

Run commands from the repository root. Build the exact llama.cpp revision recorded in the Alder Lake benchmark CSV.

```bash
python3 kit.py build --machine alder-lake \
    --revision 6e57182938fdf4a0a201d12efadef3534b8bed4d --jobs 4
```

The kit clones llama.cpp into `llama.cpp/` when needed and creates the CPU runtime under `llama.cpp/build-cpu/`. It checks out the requested revision in that clone. If the clone already exists and lacks the revision, fetch it before retrying. `--jobs` sets build parallelism. `--threads` on `serve` or `bench` controls generation threads.

For Coffee Lake hybrid inference, build the pinned CUDA runtime and start with the `coffee-general` preset on the tested RTX 2070. [CUDA build instructions](docs/cuda-notes.md) · [Presets, overrides and GPU safeguards](docs/coffee-lake-integration.md)

## Benchmark the Alder Lake baseline

Start with Q2_K at four generation threads and a 4,096-token context.

```bash
python3 kit.py bench --profile alder-lake-cpu \
    --quant Q2_K --threads 4 --context 4096 --port 0 --repeats 3
```

The first run can download the requested quantization from the [GGUF model repository](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF). Later runs can reuse the runtime’s Hugging Face cache. To use an existing file, add `--model /absolute/path/to/model.gguf`. For a split GGUF, pass the first shard and keep all shards in the same directory. The exporter labels local files as `custom`, so record the actual quantization separately.

The measured CPU configuration used twelve batch threads, one inference slot, mmap and lazy loading, CPU placement of matching per-layer embeddings, Q8_0 KV cache, Flash Attention and no multimodal projector. The thread sweep changes generation threads while keeping batch threads fixed.

```bash
# Six Q2_K thread counts at 4K, then 8K, 16K and 32K at four threads.
bash benchmark-alder-lake.sh q2

# Six Q4_K_M thread counts at 4K.
bash benchmark-alder-lake.sh q4

# Run all 15 configurations in sequence.
bash benchmark-alder-lake.sh all
```

The sweep uses 2, 4, 6, 8, 12 and 16 generation threads. Each configuration runs a warmup followed by three short and three long requests, with 128 generated tokens per measured request. The Alder Lake run recorded 333 and 1,813 prompt tokens. The matrix therefore measures 90 requests, excluding warmups. An allocated context is separate from processing actual long prompts. The Coffee Lake long-input benchmark remains a separate research driver.

Run on AC power with consistent power settings and minimal background activity. Monitor memory, swap and I/O with `free -h` and `vmstat 2` in another terminal. Q4_K_M can put 32 GB systems under substantial memory pressure. The runner waits 30 seconds between configurations by default. Set `COOLDOWN_SECONDS=60 bash benchmark-alder-lake.sh q2` to change the wait. Ordinary benchmark failures are logged while the matrix continues. The script exits nonzero if any benchmark or the CSV export fails.

For SSH runs, start `tmux new-session -s qwen-benchmark` before launching the matrix. Detach with Ctrl+B then D and reconnect with `tmux attach -t qwen-benchmark`. Check the saved log and execution summary if the session has exited.

## Serve locally

```bash
python3 kit.py serve --profile alder-lake-cpu \
    --quant Q2_K --threads 4 --context 4096 --port 8080
```

Open <http://127.0.0.1:8080> or query the [OpenAI-compatible API](https://github.com/ggml-org/llama.cpp/tree/6e57182938fdf4a0a201d12efadef3534b8bed4d/tools/server). Run `curl http://127.0.0.1:8080/v1/models` from another terminal and use the returned model ID with `/v1/chat/completions`. The server binds to localhost without an API key. Use an SSH tunnel for remote access. Stop the server with Ctrl+C.

## Review and reproduce results

```bash
ls -lt benchmark-alder-lake-*.log
find results -name server.log | sort
python3 compare.py results --output comparison-alder-lake.csv
```

Each run writes a UTC-stamped directory under `results/` with `metadata.json`, `server.log`, raw responses, `samples.csv`, `summary.json` and diagnostic snapshots. Failed and interrupted runs can retain partial files. The exporter includes only completed runs and writes a separate row per workload per run, with median prefill and decode throughput and sample count. Reruns append results, so pass specific run directories to `compare.py` when exporting a fresh comparison from a populated tree.

Record the GGUF revision and checksums of every shard, the runtime revision and local diff status, toolchain and build flags, host settings, prompt and generation settings, and the run IDs used in the export. The default Hugging Face lookup can change over time. Peak RSS is cumulative since server startup, while RAM and swap samples and GPU snapshots are taken after requests. Filesystem cache carries over between runs. Evaluate answer quality separately from timings.

Keep raw artifacts local. Use [docs/coffee-lake-research.md](docs/coffee-lake-research.md#sharing-research-data) for the curated dataset convention.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing `llama-server` | Build the runtime for the selected profile and check its build directory. |
| Local port is busy | Benchmarks default to `--port 0` and reject an occupied fixed port. Serving defaults to 8080. Choose another port or use `--port 0` to allocate one automatically. Automatic allocation has a small race before server startup. |
| Server exits early or exceeds readiness timeout | Check `server.log` and `metadata.json` for the command, error and status. Verify the model path, shard set, RAM and available disk space. |
| Heavy swap or stalled loading | Check `vmstat 2` for swap and I/O activity. Try Q2_K or a smaller context before attempting heavier configurations. |
| CUDA compiler errors or missing GPU device | Follow the [Coffee Lake CUDA build notes](docs/cuda-notes.md). |

## Regression checks

Run on Linux without building llama.cpp or loading a model. GitHub Actions runs the regression suite on Ubuntu with Python 3.10 and 3.12. On native Windows, the existing `test_active_listener_is_rejected` regression failed because the `SO_REUSEADDR` probe could reuse an occupied listener port. The test passed on Linux.

```bash
python3 -m unittest -v test_kit.py
python3 -m py_compile kit.py coffee_runtime.py gpu_resources.py compare.py test_kit.py research/curate.py
python3 kit.py --help
python3 kit.py build --help
python3 kit.py bench --help
python3 kit.py serve --help
python3 compare.py --help
bash -n benchmark-alder-lake.sh
```

See the [changelog](CHANGELOG.md) for release history. Repository scripts currently have no explicit redistribution license. Upstream llama.cpp, model weights and any curated datasets have their own terms.

# Qwen4-35B-A3B local inference starter kit

## Overview

Run Qwen4-35B-A3B locally with llama.cpp on Linux. This single-model starter kit builds the runtime, starts a browser and API server, and records repeatable benchmarks. Use the Alder Lake CPU path to get started without CUDA, or choose the Coffee Lake hybrid path for the tested RTX 2070 setup.

The current stable release is [v1.3.0 (Coffee Lake)](https://github.com/rachmatfebrianto/qwen4-35b-a3b-starter-kit/releases/tag/v1.3.0). [v1.2.0 (Alder Lake)](https://github.com/rachmatfebrianto/qwen4-35b-a3b-starter-kit/tree/v1.2.0) remains the original CPU-only baseline.

**Contents**

[Overview](#overview) · [Key Features](#key-features) · [Performance Highlights](#performance-highlights) · [Tested Hardware](#tested-hardware)

[Quick Start](#quick-start) · [Coffee Lake Serving Profiles](#coffee-lake-serving-profiles) · [Using the Inference Server](#using-the-inference-server) · [Benchmarking](#benchmarking) · [Reviewing Results](#reviewing-results)

[Troubleshooting](#troubleshooting) · [Regression Checks](#regression-checks) · [Research and Documentation](#research-and-documentation) · [Known Limitations](#known-limitations) · [License](#license)

## Key Features

- A pinned llama.cpp build with CPU and CUDA backends and a revision-aware Coffee Lake compatibility patch.
- Three opt-in hybrid presets with controls for dynamic MoE expert caching, CPU share and static GPU expert placement.
- Support for native Hugging Face cache symlinks and local numbered split GGUF files.
- Hybrid startup preflight, benchmark warmups, thermal and VRAM checks, and CSV export.
- A built-in llama.cpp chat interface and an OpenAI-compatible local API.

## Performance Highlights

The preset names below identify matching configurations in separate historical experimental cohorts. Decode values are median tokens per second. Counts in parentheses are per configuration.

| Coffee Lake preset | Repeated short decode (10 requests) | Diverse decode (20 requests) | 30K-input decode (6 requests) | Semantic success (72 cases) | Strict success (72 cases) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `coffee-general` | 55.109 | 42.140 | 47.747 | 66/72 | 54/72 |
| `coffee-performance` | 55.789 | 41.756 | 48.473 | 66/72 | 54/72 |
| `coffee-higher-precision` | 42.907 | 35.277 | 34.340 | 67/72 | 60/72 |

The 30K cohort evaluated 30,720 input tokens with 32,768 allocated. Interpret each column in its workload or scoring context. Production throughput depends on prompt length and repetition, quantization, runtime settings and hardware. The experiments did not establish direct expert-cache residency or cache-miss causality. [Profile comparison](data/curated/recommended-profiles.csv) · [Long-context data](data/curated/actual-long-context.csv)

The historical quality suite contains 288 chat responses. It recorded 40/40 functional Python answers, 40/40 functional SQL answers and 48/48 synthetic retrieval checks. These scores describe the archived tasks. [Quality data](data/curated/quality-summary.csv) · [Evaluation methodology](docs/coffee-lake-research.md#quality-evaluation)

## Tested Hardware

| System | CPU | RAM | Inference backend |
| --- | --- | ---: | --- |
| Alder Lake | Intel Core i7-1270P | 32 GB | CPU |
| Coffee Lake, MSI GL65 Leopard | Intel Core i7-9750H | 32 GB | CPU and CUDA hybrid on an NVIDIA GeForce RTX 2070 with 8 GB VRAM |

Both systems ran Ubuntu. Release validation covered clean CPU and CUDA builds and bounded inference. [Research hardware and runtime revision](docs/coffee-lake-research.md)

## Quick Start

### 1. Install prerequisites and clone the release

Use Ubuntu or a compatible Linux distribution with Python 3.10 or later, Git, CMake and a C/C++ compiler. The starter kit uses the Python standard library. Budget roughly 45 GB free for one quantization or 80 GB for both quantizations and the builds. Check current model sizes and available space on the drive that will hold the weights.

```bash
sudo apt update
sudo apt install -y git cmake build-essential libcurl4-openssl-dev python3 curl tmux
python3 --version
free -h
df -h .

git clone --branch v1.3.0 https://github.com/rachmatfebrianto/qwen4-35b-a3b-starter-kit.git
cd qwen4-35b-a3b-starter-kit
```

### 2. Build the runtime

Choose one build from the repository root. `--jobs` controls compilation parallelism. Serving and benchmark commands use `--threads` for generation threads.

**Alder Lake CPU**

```bash
python3 kit.py build --machine alder-lake \
    --revision 6e57182938fdf4a0a201d12efadef3534b8bed4d --jobs 4
```

The kit clones llama.cpp into `llama.cpp/` when needed and places the CPU binary in `llama.cpp/build-cpu/bin/`.

**Coffee Lake CUDA hybrid**

Install an NVIDIA driver, a CUDA toolkit that provides `nvcc`, and a suitable CUDA host compiler before building. The verified setup used CUDA 12.4.131 and explicitly selected GNU 13.4.0 as the CUDA host compiler. The paths below match that setup. Adjust them to your installation. [Toolchain, driver and compatibility details](docs/cuda-notes.md)

```bash
nvidia-smi
/usr/bin/nvcc --version
/usr/bin/g++-13 --version

CUDACXX=/usr/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-13 \
    python3 kit.py build --machine coffee-lake --cuda-compat \
    --revision 6e57182938fdf4a0a201d12efadef3534b8bed4d --jobs 4

./llama.cpp/build-cuda/bin/llama-server --list-devices
```

Check that the CUDA binary lists your GPU before serving. The Coffee Lake build creates CPU and CUDA binaries and targets compute capability 7.5. Use a dedicated checkout for the opt-in patch. An existing llama.cpp checkout must already be at the pinned commit, with the expected original or already patched source. [Patch behavior](docs/cuda-notes.md)

### 3. Prepare the model

For CPU-only serving or `coffee-general`, you can omit `--model`. The runtime uses the selected quantization from the Hugging Face model repository and can download it on first use. For a pinned model snapshot, an existing cache, or either preset with static placement, supply a local first shard.

To prepare local weights, download all three shards for your quantization from the [validated Hugging Face snapshot](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06). You can download them manually or use the optional `hf` CLI. To install `hf` outside the repository, use a virtual environment. On Ubuntu, install `python3-venv` if virtual environment creation is unavailable. [Hugging Face CLI installation](https://huggingface.co/docs/huggingface_hub/main/guides/cli#install-with-pip)

```bash
python3 -m venv "$HOME/.venvs/qwen-hf"
source "$HOME/.venvs/qwen-hf/bin/activate"
python -m pip install --upgrade huggingface_hub
hf --help
```

With that environment active, run the download command for the quantization you need. Add `--dry-run` to preview the selected shards and their sizes before downloading.

```bash
MODEL_DIR="$HOME/models/qwen4-35b-a3b"
MODEL_REV=3491e7cd686ae33d406931faf76db98fc6cb9c06

# Q2_K for CPU, coffee-general or coffee-performance
hf download ggml-org/Qwen4-35B-A3B-GGUF --revision "$MODEL_REV" \
    --include 'Qwen4-35B-A3B-Q2_K-*.gguf' --local-dir "$MODEL_DIR"

# Q4_K_M for coffee-higher-precision
hf download ggml-org/Qwen4-35B-A3B-GGUF --revision "$MODEL_REV" \
    --include 'Qwen4-35B-A3B-Q4_K_M-*.gguf' --local-dir "$MODEL_DIR"
```

Set these paths in the shell you use to serve. If the model is already cached, point `MODEL_DIR` at the Hugging Face snapshot directory containing the numbered symlinks. Keep each shard set together with its original filenames. Use the numbered snapshot path even when it is a symlink.

```bash
MODEL_DIR="$HOME/models/qwen4-35b-a3b"
Q2_MODEL="$MODEL_DIR/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf"
Q4_MODEL="$MODEL_DIR/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
```

### 4. Start serving

**Alder Lake CPU**

```bash
python3 kit.py serve --profile alder-lake-cpu \
    --quant Q2_K --threads 4 --context 4096 --port 8080
```

**Coffee Lake hybrid**

```bash
python3 kit.py serve --preset coffee-general --port 8080
```

For either example, add `--model "$Q2_MODEL"` to select the local Q2_K files. On Coffee Lake you can also use the CPU binary by selecting `--profile coffee-lake-cpu` in the CPU command. Leave the server running while you [open the chat UI or send an API request](#using-the-inference-server).

## Coffee Lake Serving Profiles

| Preset | Quantization | Generation threads | Allocated context | GPU expert cache | Expert CPU share | Static GPU expert blocks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `coffee-general` | Q2_K | 6 | 32,768 | 3,072 MiB | 0.0 | 0 |
| `coffee-performance` | Q2_K | 6 | 32,768 | 3,072 MiB | 0.0 | 1 |
| `coffee-higher-precision` | Q4_K_M | 6 | 32,768 | 3,072 MiB | 0.0 | 1 |

Start with `coffee-general` on the tested hardware. Try `coffee-performance` for repeated workloads, or `coffee-higher-precision` if you want Q4_K_M. Expert CPU share configures how the runtime handles cache misses after a positive cache fills. Explicit flags override preset values. [Preset and preflight details](docs/coffee-lake-integration.md)

Run one server at a time. A nonzero `--static-gpu-moe-layers` setting requires `--model` with the **local numbered first shard**. The kit reads its GGUF metadata to validate the pilot architecture before setting placement. `--quant` selects the default Hugging Face download when no local path is supplied. The local file determines the actual quantization when you use `--model`.

```bash
python3 kit.py serve --preset coffee-general --port 8080
python3 kit.py serve --preset coffee-performance --model "$Q2_MODEL" --port 8080
python3 kit.py serve --preset coffee-higher-precision --model "$Q4_MODEL" --port 8080
```

<details>
<summary>Equivalent serving commands with explicit settings</summary>

```bash
# coffee-general
python3 kit.py serve --profile coffee-lake-hybrid --quant Q2_K \
    --threads 6 --context 32768 --expert-cache 3072 --expert-cpu-share 0.0 \
    --static-gpu-moe-layers 0 --port 8080

# coffee-performance
python3 kit.py serve --profile coffee-lake-hybrid --quant Q2_K --model "$Q2_MODEL" \
    --threads 6 --context 32768 --expert-cache 3072 --expert-cpu-share 0.0 \
    --static-gpu-moe-layers 1 --port 8080

# coffee-higher-precision
python3 kit.py serve --profile coffee-lake-hybrid --quant Q4_K_M --model "$Q4_MODEL" \
    --threads 6 --context 32768 --expert-cache 3072 --expert-cpu-share 0.0 \
    --static-gpu-moe-layers 1 --port 8080
```

</details>

## Using the Inference Server

Open the built-in llama.cpp Web UI at <http://127.0.0.1:8080> after the model loads. The kit binds to loopback without an API key. Keep it local or use the SSH tunnel below. Stop the server with Ctrl+C in the serving terminal. [llama.cpp server API and UI](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

From another terminal, check readiness and list models. During loading, the health endpoint can return HTTP 503. When ready, it reports `{"status":"ok"}`.

```bash
BASE_URL=http://127.0.0.1:8080
curl -fsS "$BASE_URL/health"
curl -fsS "$BASE_URL/v1/models"
```

Send a chat request using the model ID reported by the server. This example uses Python to quote that ID correctly in the JSON body.

```bash
BASE_URL=http://127.0.0.1:8080
MODEL_ID=$(curl -fsS "$BASE_URL/v1/models" \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')

python3 - "$MODEL_ID" <<'PY' | curl -fsS "$BASE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' --data-binary @-
import json
import sys

print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "Explain virtual memory in two sentences."}],
    "max_tokens": 128,
    "temperature": 0,
    "stream": False,
}))
PY
```

Look for `choices[0].message.content` in the response. If you chose a different port, update the base URL.

### SSH port forwarding

Run this on the client machine and leave it open. Replace `user@linux-host` with your SSH login. With inference running on the remote host at port 8080, open <http://127.0.0.1:8080> on the client or reuse the API examples above.

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 user@linux-host
```

### Optional clients

External client integration was outside release validation.

#### AIChat

Download the binary for your platform from [AIChat's official releases](https://github.com/sigoden/aichat/releases/latest). Once llama.cpp is ready, print the actual model ID and locate AIChat's `config.yaml`.

```bash
curl -fsS http://127.0.0.1:8080/v1/models \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])'
aichat --info | grep config_file
```

Replace `PASTE_MODEL_ID_HERE` with the full ID returned by the server. Keep it quoted because the ID can be a path. For an existing configuration, add the client to the existing `clients` list. The top-level `model` selects the first chat model on that client. The kit's local server needs no API key. [AIChat configuration guide](https://github.com/sigoden/aichat/wiki/Configuration-Guide#add-client-for-openai-compatible-api-provider)

```yaml
model: local-llama
clients:
  - type: openai-compatible
    name: local-llama
    api_base: http://127.0.0.1:8080/v1
    models:
      - name: "PASTE_MODEL_ID_HERE"
```

Start the interactive chat or submit a single prompt. [AIChat command-line guide](https://github.com/sigoden/aichat/wiki/Command-Line-Guide#examples)

```bash
aichat
aichat "Explain virtual memory in two sentences."
```

#### Open WebUI

When its backend runs on the same host as llama.cpp, add an OpenAI-compatible Chat Completions connection at `http://127.0.0.1:8080/v1` with no authentication. In a container, use an address reachable from the Open WebUI backend. Container loopback refers to the container itself. [Open WebUI llama.cpp guide](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-llama-cpp/)

### GPU monitoring

On the inference host, run `nvidia-smi` before serving to check for existing GPU processes. In another terminal, sample temperature, VRAM use and GPU utilization every two seconds during inference.

```bash
nvidia-smi
nvidia-smi --query-gpu=name,temperature.gpu,memory.used,memory.total,utilization.gpu \
    --format=csv --loop=2
```

Stop the monitor with Ctrl+C. To stop inference, press Ctrl+C in the serving terminal. Ordinary serving runs a startup preflight and has no continuous thermal shutdown monitor. `nvidia-smi` reports readings without stopping the server. The kit's thermal and VRAM guards apply only to benchmarks and check between requests. [NVIDIA monitoring reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

## Benchmarking

Stop the interactive server first to avoid competing for memory. `bench` launches and cleans up its own server, and `--port 0` chooses a free port.

```bash
# Alder Lake, Q2_K at four threads and 4,096 context tokens
python3 kit.py bench --profile alder-lake-cpu \
    --quant Q2_K --threads 4 --context 4096 --port 0 --repeats 3

# Coffee Lake, with one extra warmup per workload
python3 kit.py bench --preset coffee-general \
    --workload-warmup 1 --port 0 --repeats 3
```

Both `serve` and `bench` run hybrid startup preflight for CUDA capability and free GPU memory. For `bench` with a Coffee Lake preset, the sampled stop thresholds are 85 °C and 7,680 MiB of used VRAM. Checks run before launch, after readiness and after each warmup or measured request. They can stop subsequent work and preserve completed samples. They cannot interrupt an active inference request. Serving preflight is a startup check. [Guard behavior and overrides](docs/coffee-lake-integration.md#gpu-preflight-and-benchmark-limits)

To reproduce the published Alder Lake sweep, choose one mode:

```bash
bash benchmark-alder-lake.sh q2
bash benchmark-alder-lake.sh q4
bash benchmark-alder-lake.sh all
```

The full sweep runs 15 configurations and records 90 measured requests. It uses generation thread counts of 2, 4, 6, 8, 12 and 16 at 4,096 context tokens for each quantization, plus three larger Q2_K context allocations at four threads. Every configuration runs one startup warmup and three measured requests per workload. The runner waits 30 seconds between configurations by default. Set `COOLDOWN_SECONDS=60` before the command to change it. For a remote sweep, use `tmux` so the session can continue after you disconnect. [Historical Alder Lake CPU data](data/curated/alder-lake-cpu.csv)

## Reviewing Results

```bash
ls -lt benchmark-alder-lake-*.log
find results -name server.log | sort
python3 compare.py results --output comparison-alder-lake.csv
```

Each benchmark writes a UTC-stamped directory under `results/` with `metadata.json`, `server.log`, raw responses, `samples.csv` as measured samples arrive and a `summary.json` on shutdown. Interrupted runs can retain partial files. The exporter reads completed runs only and writes one row per workload and run, including sample count and median prefill and decode rates. Pass individual run directories instead of `results` to scope a comparison.

When comparing machines or settings, record the model snapshot and shard checksums, runtime revision, build settings, workload and run IDs. Local `--model` runs are labeled `custom` in the export, so record the actual quantization as well. Keep raw results private if they contain host details or prompt and response text.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing `llama-server` | Build the backend selected by the profile and check `llama.cpp/build-cpu/bin/` or `llama.cpp/build-cuda/bin/`. |
| CUDA compilation fails or no GPU appears | Check `nvidia-smi`, the toolkit and host compiler, and the CUDA binary's `--list-devices` output. [CUDA build notes](docs/cuda-notes.md) |
| Static placement rejects the model | Pass the local numbered first shard and keep the complete set in the same directory. Check that the file matches the pilot architecture. |
| Hybrid preflight reports low VRAM | Check other GPU workloads with `nvidia-smi`. Free resources you control or lower the expert-cache budget. Preflight is a lower-bound check. Actual allocation also depends on the model, context and runtime buffers. |
| Model loads slowly or swaps heavily | Check `free -h` and `vmstat 2`. Try Q2_K or a smaller context. Q4_K_M can put a 32 GB system under substantial memory pressure. |
| Port already in use | Choose a different port or pass `--port 0` and use the printed address. |
| Benchmark fails or times out | Inspect `server.log` and `metadata.json` in the run directory for the resolved command and failure status. |

## Regression Checks

Run these on Linux without building the runtime or loading a model. GitHub Actions runs regression checks on Ubuntu with Python 3.10 and 3.12.

```bash
python3 -B -m unittest -v test_kit.py
python3 -B kit.py build --help
python3 -B kit.py serve --help
python3 -B kit.py bench --help
python3 -B compare.py --help
bash -n benchmark-alder-lake.sh
```

## Research and Documentation

- [Coffee Lake CUDA build notes](docs/cuda-notes.md) and [serving and benchmark configuration](docs/coffee-lake-integration.md)
- [Historical research, evaluation and limitations](docs/coffee-lake-research.md) and [twelve curated datasets with their data dictionary](data/curated/README.md)
- [Changelog](CHANGELOG.md) and [LLM Inference Engineering by Rachmat Febrianto](https://rachmat.jarcode.workers.dev/)

The public commands let you run fresh benchmarks and compare them with the curated historical aggregates. The curation script regenerates the original CSVs when given the private source workspace and reconciled scores. Raw archives, transcripts, grading packets and prompts remain privately preserved. [Curation inputs and method](data/curated/README.md#reproduce-the-csvs)

## Known Limitations

- Linux is the validated inference platform. Native Windows has a known occupied-port regression in `test_active_listener_is_rejected`, where the `SO_REUSEADDR` probe can reuse an occupied listener port.
- Static expert placement validates the pilot GGUF architecture, and the CUDA build targets the tested Coffee Lake GPU generation.
- A 32,768-token setting allocates context capacity. The historical long-context matrix verified up to 30,720 evaluated input tokens. The bundled benchmark uses its own shorter workload prompts.
- Hybrid preflight checks startup conditions. Thermal and VRAM guards are benchmark-only and sample at request boundaries.

## License

The repository scripts currently have no explicit redistribution license. Check the applicable terms for upstream llama.cpp, model weights and curated datasets.

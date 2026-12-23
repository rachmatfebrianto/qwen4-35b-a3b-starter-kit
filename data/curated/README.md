# Curated Qwen4-35B-A3B research data

These CSVs summarize historical experiments. The CPU host is Alder Lake, and the hybrid host is Coffee Lake with an RTX 2070. Both used Ubuntu, llama.cpp revision `6e57182938fdf4a0a201d12efadef3534b8bed4d`, and the Qwen4-35B-A3B GGUF pilot. The Coffee Lake CUDA checkout included the captured compatibility change. Q2_K and Q4_K_M identify model quantizations. The observed cache snapshot was `3491e7cd686ae33d406931faf76db98fc6cb9c06`. Release validation verified the shard digests and ran hardware smoke tests separately from these experiments.

## Datasets and provenance

| Dataset | Historical source and configuration | Sample coverage and limitations |
| --- | --- | --- |
| [Alder Lake CPU](alder-lake-cpu.csv) | Completed `results/` samples joined to metadata, Q2_K and Q4_K_M thread sweep plus Q2_K context allocation | 90 requests. Two measured rows from incomplete runs are excluded. |
| [Coffee Lake baseline](coffee-lake-baseline.csv) | `telemetry/20261220-223541/events.csv` joined to raw runs by unique timestamp interval and settings | 120 requests across CPU and hybrid. This is the initial baseline sweep, a subset of the full Coffee Lake ledger. |
| [Dynamic expert cache](dynamic-expert-cache.csv) | `expert-20261221-080339` event windows and raw results, 256–3,072 MiB | 60 requests. Throughput and configured budget are observed. Expert residency and miss causality were not directly measured. |
| [Expert CPU share](expert-cpu-share.csv) | `cpu-share-20261221-085842` event windows and raw results; 3,072 MiB cache | 72 requests. The share is a configured fraction handled by the CPU after the GPU cache fills. |
| [OS tuning](os-tuning.csv) | `os-tuning-20261221-105917` successful event run IDs, two rounds of A–D, swappiness 10/60 and powersave/performance | 160 requests. Median decode changes were small on this host. |
| [Request position](request-position-latency.csv) | Same OS cohort as above pooled across cases. Five short then five long measured requests per run | Two views of the same 160 requests. Absolute sequence starts at 1. Workload phase groups first versus later. First-workload penalties are observations. |
| [Warmup](workload-warmup.csv) | `warmup-20261221-121349` successful run IDs, measured samples and recorded warmup times; 0/1/2 added warmups per workload | 120 measured requests. The global warmup is excluded. |
| [Static expert placement](static-expert-placement.csv) | `static-benchmark-20261221-142818` events joined once to their raw benchmark samples | 320 measured requests, already represented in the core ledger. Peak VRAM is sampled. |
| [Mixed workloads](mixed-workloads.csv) | `mixed-results/20261221-130358` and `mixed-static-results/20261221-155346` completed sessions | 160 mixed and 320 mixed-static requests. M1 groups short then long, M2 alternates, M3 shuffles with seed 42, and M4 pools diverse tasks. |
| [Actual long context](actual-long-context.csv) | `long-context-results/20261221-170441` and the separate 2,048-token smoke | 144 matrix requests plus one smoke. Tests used six targets from 2,048 through 30,720, with 32,768 allocated. Reported evaluated tokens and truncation are recorded independently. |
| [Quality summary](quality-summary.csv) | Verified 269 original and 19 recovery chat responses, archived automatic scores, isolated Python checks, and recovered SQL and systems grades with independent SQL reproduction | 288 cases, 72 per profile. Metric rows reuse the same responses. Synthetic targets, subjective rubric and custom composites limit generalization. See [evaluation methodology](../../docs/coffee-lake-research.md#quality-evaluation). |
| [Recommended profiles](recommended-profiles.csv) | Join static short requests, mixed-static M4 diverse requests and quality profiles by quantization and placement | Per row 10 short, 20 diverse and 72 quality cases. Separate cohorts. Historical observations, not validation of the integrated presets. |

## Columns and units

- **Configuration.** `backend` is CPU or hybrid. `quant` identifies GGUF quantization. `threads` is generation threads. `context_tokens` is allocated capacity. `cache_mib` is the configured GPU expert-cache budget in MiB. `cpu_share` is a fraction from 0 to 1 and is inactive with cache disabled. `static_blocks` counts final GPU expert blocks. `os_case`, `swappiness`, `governor`, `placement_case`, `experiment`, `case` and `workload` retain the relevant experimental grouping.
- **Measured rows.** `runs` counts distinct successful sessions or kit runs in the group. `requests` counts measured requests. `median_prefill_tok_s` and `median_decode_tok_s` are medians in tokens/s. `median_wall_seconds` and `p95_wall_seconds` use seconds, with p95 defined as rank ceil(0.95 × n). Medians pool the underlying requests. Small cohorts have coarse p95 estimates. Rates and durations are rounded to six decimal places.
- **Experiment-specific fields.** `grouping` and `position` identify the two request-position views. `workload_warmups` counts added requests per workload. `median_workload_warmup_seconds` is the median per-run duration of those added warmups for the workload. `peak_sampled_vram_mib` is the highest event-recorded GPU memory use in the group. `target_tokens`, `min_evaluated_tokens` and `max_evaluated_tokens` are input token counts. `truncated_requests` counts true runtime reports.
- **Quality and presets.** `profile`, `category`, and `metric` identify the score. `numerator` and `denominator` are counts of applicable outcomes, reference checks, matched pairs or rubric points. `responses` counts corpus responses in the group. In the preset sheet, `short_requests`, `diverse_requests` and `quality_cases` are separate denominators. Each decode column is a median tokens/s. `semantic_success` and `strict_success` count passing cases.

## Reproduce the CSVs

Run the standard-library curation script against the preserved local research workspace and the reconciled quality summary. Use a fresh output directory.

```bash
python3 research/curate.py --workspace /path/to/qwen4-research \
    --quality-summary /path/to/quality-evaluation-summary.json \
    --output /path/to/fresh-curated-output
```

The script reads recorded results and emits allowlisted fields. It does not run a model or use the benchmark drivers. Archive contents, manual transcripts, prompt and response texts, blind maps, host identifiers, filesystem paths and raw command lines stay in the private research workspace. The optional `--manifest` path captures per-file source notes, row counts and SHA-256 values.

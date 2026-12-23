# Coffee Lake research and reproduction

This Qwen4-35B-A3B pilot compares CPU-only and CPU/CUDA inference on two Ubuntu systems. The Coffee Lake research system is an MSI GL65 Leopard with an i7-9750H, 32 GB RAM and an RTX 2070 with 8 GB VRAM. The Alder Lake baseline is an i7-1270P with 32 GB RAM. Both used llama.cpp revision [`6e57182938fdf4a0a201d12efadef3534b8bed4d`](https://github.com/ggml-org/llama.cpp/commit/6e57182938fdf4a0a201d12efadef3534b8bed4d).

Release validation covered clean Linux CPU and CUDA builds and bounded inference on Alder Lake and Coffee Lake. Those validation requests are tracked separately from the historical research below. See the [CUDA build notes](cuda-notes.md) and [Coffee Lake configuration](coffee-lake-integration.md) for the pinned patch, presets, overrides, GGUF layout checks, preflight and benchmark safeguards.

## Performance evidence

- The historical record contains **2,099 requests**, excluding warmups and failed startups. The archive verifies 2,094 of these, including 1,791 performance requests (90 Alder Lake and 1,701 Coffee Lake), 15 quality smoke requests and 288 chat quality responses. A recovered, checksum-verified conversation transcript supports the other five manual chat diagnostics.
- On the historical static-placement suite, Q2_K S1 (one static block, 3,072 MiB cache) reached a median **55.789 decode tokens/s** over ten repeated short requests. The Q2_K S0 M4 diverse sequence measured **42.140 decode tokens/s** over twenty requests. These are distinct workloads. They do not establish general production throughput or isolate the effect of placement.
- The long-context performance matrix evaluated up to **30,720 input tokens**. This is separate from allocating a 32,768-token context and from the quality suite's synthetic retrieval test.
- Small expert caches degraded observed throughput. Controlled Linux OS tuning showed negligible median decode improvement. First calls after starting or switching workloads could be disproportionately slow. Workload-aware warmup and mixed cases provide separate evidence. These observations do not establish direct cache residency or cache-miss causality.
- A simultaneous inference server coincided with a CUDA allocation failure. The main chat quality run was interrupted at a sampled **85.06 °C**. Recovery finished 19 missing cases under different cooling conditions. Treat recovery as a distinct session when interpreting performance.

The [curated data dictionary](../data/curated/README.md) links the derived datasets to their source cohorts and explains their columns and sample counts.

## Quality evaluation

Raw completion was useful for controlled performance requests. Its initial smoke did not serve the assistant-quality protocol, which used `/v1/chat/completions` with the model chat template, temperature zero, fixed seed, case-specific output budgets and archived expected results. The quality corpus contains 72 cases per profile across four profiles. The original run contributed 269 responses, and a cooled recovery session contributed 19 distinct profile/case pairs.

| Metric | Observed score |
| --- | ---: |
| Reasoning | 40/40 |
| Instruction following | 40/40 |
| JSON semantic / strict | 40/40 / 6/40 |
| Synthetic retrieval | 48/48 |
| Python function / original assertions / strict format | 40/40 / 112/112 / 36/40 |
| SQL recorded / independently reproduced | 40/40 / 40/40 |
| Systems rubric points / fully satisfied cases | 134/160 / 18/40 |
| S0/S1 exact final-answer and reasoning-string equality | 144/144 pairs |

The synthetic retrieval matrix crosses four target lengths (4,096, 8,192, 16,384 and 30,720) with three insertion positions (beginning, middle and end) across the four profiles. Profile equality is exact string equality in the sampled dataset, including recovery. It does not imply equivalence across templates, seeds or other tasks.

Python scores use the independent 01D blinded evaluation and unchanged assertions. The initial isolation preflight stopped before executing an answer. Later isolated runs passed all archived checks. Markdown fences and extra demonstration code counted separately as formatting failures. The recovered SQL grading record agrees with a new isolated read-only SQLite run on the exact prompt-defined six-row fixture. The historical executor's configuration is unavailable. Systems grades retain original subjective four-criterion judgments. Q2_K scored 33/40 per placement with 4/10 completely satisfied, and Q4_K_M scored 34/40 with 5/10 completely satisfied.

The custom **semantic task success** metric allows normalized JSON and Python format corrections, requires functional correctness, and counts a systems response only if all four criteria pass. **Strict task success** also requires strict JSON and Python formatting. Q2_K scored 66/72 semantic and 54/72 strict per placement. Q4_K_M scored 67/72 and 60/72 per placement. These describe the archived tasks. They do not measure general intelligence.

## Tooling and release boundaries

The starter kit contains the reusable runtime and benchmark lifecycle. The standard-library [curation script](../research/curate.py) derives aggregates from preserved evidence without inference. Model-specific mixed, static, long-context, chat and thermal recovery drivers and the historical OS-tuning scripts stay in the separate research workspace. Independent quality graders and their private packet mappings also stay outside Git.

Keep raw archives, prompts, answers, diagnostics and original grading notes private. The twelve curated datasets contain the aggregate results used in this release.

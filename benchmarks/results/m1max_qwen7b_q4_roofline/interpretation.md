# Interpretation — `m1max_qwen7b_q4_roofline`

**Question.** Before running anything, what does a memory-bandwidth roofline predict for batch-1
decode of the frozen primary model on an M1 Max, and how close does `llama.cpp` get?

**Gate 1 status:** `pass` (3 pass / 0 warn / 0 fail) — see `gate_report.json`.
Harness commit: `5aff31e56d4e84a00b08d03f843e04d328cf0d7f` (a pre-release development commit; clean
tree at run time, `harness_git_dirty: false` in `environment.json`). Recorded with the manifest and
summary schemas (`models[]` with one `role: primary`, `concurrency`, `load`, `measurement_window`,
`aggregation.source_statistic`).

## Prediction (from `roofline_estimate.json`)

`tools/roofline_estimator.py --memory-bandwidth-gbps 400 --context-length 512 --prompt-tokens 512`

Weight traffic comes from the checked-in deterministic GGUF tensor profile
(`gguf_tensor_profile.json`), generated read-only from the frozen GGUF headers and tied to the
`model_manifest.json` SHA-256:

| Quantity | Value | Source / formula |
|---|---:|---|
| Frozen GGUF files on disk (two parts) | 4,683,073,632 B (4.68 GB) | `model_manifest.json` / `model_lock.yaml` |
| Tensor data in the GGUF files | 4,677,120,000 B | `gguf_tensor_profile.json` (339 tensors) |
| GGUF metadata and alignment overhead | 5,953,632 B | not read per token |
| Weight traffic per decoded token | 4,370,560,992 B (4.371 GB) | tensor data − full `token_embd.weight` (306,561,024 B) + one Q4_K embedding row (2,016 B); `output.weight` included in full (447,068,160 B, 10.23% of weight traffic) |
| KV cache bytes per token | 57,344 B (56 KiB) | 2 (K,V) × 28 layers × 4 KV heads × 128 head_dim × 2 B |
| KV bytes read per decoded token at 512 ctx | 29,360,128 B (28.0 MiB) | 57,344 × 512 |
| Bytes read per decoded token (batch 1) | 4,399,921,120 B (4.400 GB) | weight traffic + KV read (KV share 0.67%) |
| Idealized decode estimate | **90.9 tokens/s** | 400 GB/s ÷ 4.400 GB/token |
| Idealized prefill rate (512 tokens) | 683 tokens/s (749 ms) | 2 × 7.61e9 params × 512 ÷ 10.4 TFLOPS |

The 90.9 tokens/s figure is an idealized first-order estimate for batch 1: it assumes all 400 GB/s
of theoretical unified-memory bandwidth is used to stream weight bytes, with no kernel overhead,
no sampling cost and no compute bottleneck. The KV share at 512-token context is only 0.67% of
bytes read, so short-context decode is dominated by weight traffic.

KV-cache traffic is approximated using the initial 512-token context. The actual KV-cache read
volume increases slightly during generation as the context grows (from 512 toward 640 tokens over
128 generated tokens), so 90.9 tokens/s is a slight overestimate. Weight traffic is modeled at
tensor level from the frozen GGUF headers: `token_embd.weight` contributes one embedding row per
token instead of the full tensor, `output.weight` (untied LM head) is included in full, and GGUF
metadata/alignment bytes (5,953,632 B) are excluded.

## Measurement (five runs × five requests, two warmup requests per run)

Frozen configuration: Qwen2.5-7B-Instruct Q4_K_M split GGUF (verified against `model_lock.yaml`
and `model_manifest.json` before launch), `llama-server` 9000 (`1a03cf47f`) with Metal, 29/29
layers offloaded, `-c 2048`, 6 generation threads, one slot, `load.pattern: sequential`,
`concurrency: 1`, greedy decoding (`temperature 0`, `top_p 1`, `top_k 40`, `seed 0`),
`ignore_eos: true` so every request emits exactly 128 tokens, pinned chat template SHA-256
`cd8e9439…527f` (identical on all prompts), 512-token prompts across three distinct prompt texts.

| Metric | Value | Notes |
|---|---:|---|
| Run-level median decode rate (`decode_tokens_per_sec_median`) | **49.46 tokens/s** | median of five run medians (49.38–49.73) |
| Per-run decode rate (`decode_tokens_per_sec`) | 49.38–49.73 tokens/s | median per-request rate `(N − 1) / (t_last − t_first)` within each run |
| Run-level median TPOT (`tpot_median_ms`) | 20.22 ms | reciprocal of 49.46 tokens/s |
| Run-level p95 of run medians (`tpot_p95_ms`) | 20.25 ms | across runs, not request-level p95 (`p95_basis: runs`) |
| TTFT (`ttft_p50_ms` per run; `ttft_median_ms`) | 966.81 ms | includes prefill, queueing, first-token emit; run-level p95 983.93 ms |
| Aggregate throughput (`throughput_tokens_per_sec_median`) | 36.15 tokens/s | aggregate output tokens ÷ `measurement_window.duration_s` (run range 35.92–36.21) |
| CV of `decode_tokens_per_sec` across runs | 0.33% | target ≤ 5% (warn); population `runs` |
| CV of TPOT across runs | 0.33% | population `runs` |
| CV of TTFT across runs | 0.96% | population `runs` |
| CV of throughput across runs | 0.31% | population `runs` |
| Peak process RSS (max across runs) | 5.04 GB | `scope: process`, unified memory; run range 5.01–5.04 GB; includes mmap'd weights and buffers |
| Client timing granularity | `client_token` | one token ID per SSE content event across all 3,200 measured content chunks (25 requests × 128 tokens) |
| Token counting | `runtime_usage` | 128 output tokens observed per request in every run |
| Prompt token check | 3/3 prompts match runtime `/tokenize` | 512 = 512 under pinned tokenizer |
| Deterministic outputs | identical within each prompt | `deterministic_outputs_identical: true` in all five runs |

`experiment_summary.json` declares `aggregation.level: runs` and `aggregation.source_statistic`:
each run contributes its request-level median TTFT/TPOT (`run_manifest.ttft_p50_ms`,
`run_manifest.tpot_p50_ms`), its run decode rate (`run_manifest.decode_tokens_per_sec`) and its
run throughput (`run_manifest.throughput_tokens_per_sec`). Summary medians/p95 are computed across
those five run-level statistics; they are never calculated from request-level p95 values.

## Ratio and explanation

**Measured / idealized estimate = 49.46 / 90.9 = 0.544×** (assertion range 0.45–0.75, pass).

Measured decode is about 0.54× of the idealized first-order estimate. This ratio is measured
decode divided by an idealized estimate, not a bandwidth-utilization or memory-efficiency
measurement. The remaining gap is expected and is the central point: the estimate assumes perfect
streaming of weight bytes, while the runtime spends time on kernel dispatch and synchronization,
attention/scoring and sampling operations, and imperfect memory-system utilization. Process RSS
peaked at 5.04 GB — 4.68 GB of weights plus KV cache, compute buffers and runtime overhead —
consistent with a model that fits in unified memory and is not swapping during measured requests.

Server-side timings reported by `llama.cpp` agree with the client view: run 1, first measured
request reports prompt evaluation 957.7 ms for 512 tokens (534.6 tokens/s) and generation
2554.3 ms for 128 tokens (50.11 tokens/s), against client-observed TTFT 966.0 ms and TPOT
20.11 ms. Prefill effectively reaches ~78% of the crude 683 tokens/s compute estimate (which
ignores attention quadratic cost, memory time and launch overhead and is not part of the Gate 1
ratio assertion).

## Clean-checkout verification

A detached clean worktree of the pre-release repository (the unit test suite passes) reran the
procedure on the same M1 Max setup using the same hash-verified model files via
`LLM_PERF_MODEL_DIR`. Gate 1 remained `pass` (3 pass / 0 warn / 0 fail): median
`decode_tokens_per_sec` was 49.33 tokens/s (−0.27% vs the committed bundle's 49.46 tokens/s),
CV across runs was 1.22% (vs 0.33%, still below the 5% target), and the measured / idealized
estimate ratio was 0.543× vs 0.544×. The small shift is ordinary run-to-run
variation; the interpretation is unchanged. This is a second execution on the same M1 Max — a
clean-checkout reproducibility signal, not independent external reproduction on another machine
or by another party. The committed bundle remains the single canonical reference; the clean rerun
was a temporary verification worktree and is not stored here.

## What the result does not say (limitations)

- Evidence applies only to this M1 Max 32 GB (macOS 27.2.1), this `llama.cpp` build
  (`version 9000 (1a03cf47f)`), this Q4_K_M split GGUF, batch 1, 512-token prompts, 128
  generated tokens and `-c 2048`. Other Macs, quantizations, context lengths, runtimes or NVIDIA
  GPUs are not implied to match.
- `peak_memory` is process-scope RSS of `llama-server`, not a device-level VRAM measurement and
  not a whole-system figure; it is not directly comparable to NVIDIA VRAM readings.
- Weight traffic is modeled at tensor level from the checked-in `gguf_tensor_profile.json` (one
  embedding row per token, `output.weight` read in full, all other tensors read once; GGUF
  metadata/alignment excluded); KV traffic is approximated at the initial 512-token context, so
  actual KV traffic grows slightly during generation. The measured / idealized estimate ratio is a
  first-order comparison, not a bandwidth-utilization or memory-efficiency measurement.
- The estimator is for dense models only. Mixture-of-experts models need active-vs-total
  parameter and residency accounting; no MoE claim is made here.
- At batch > 1 weights are reused across sequences and aggregate throughput can exceed the
  single-stream roofline until compute or KV traffic dominates (see the batch-scaling table in
  `roofline_estimate.json`); no concurrency measurement is part of this bundle.
- Peak RSS includes file-backed pages of the memory-mapped GGUF, so it reflects resident pages
  during the run rather than a curated working-set breakdown.

## Reproduce

Run the benchmark first: `--overwrite` replaces the bundle directory, so generate the roofline
estimate and chart after the runner finishes.

```bash
python3 -m unittest discover -s tests -t .
python3 benchmarks/benchmark_runner.py --config benchmarks/configs/m1max_qwen7b_q4_roofline.yaml --overwrite
python3 tools/roofline_estimator.py --memory-bandwidth-gbps 400 --context-length 512 \
  --prompt-tokens 512 \
  --json-out benchmarks/results/m1max_qwen7b_q4_roofline/roofline_estimate.json
python3 tools/plot_roofline.py
python3 benchmarks/gate.py benchmarks/results/m1max_qwen7b_q4_roofline
```

Files: `experiment_config.yaml`, `resolved_config.json`, `environment.json`,
`runs/*/run_manifest.json` (×5), `runs/*/requests.jsonl` (25 measured requests),
`runs/*/warmup_requests.jsonl`, `runs/*/telemetry.jsonl`, `runs/*/telemetry_summary.json`,
`runs/*/server.log`, `runs.jsonl`, `experiment_summary.json`, `gate_report.json`,
`roofline_estimate.json`, `chart.png`, this file.

# Interpretation — `h1n_rtx4090_qwen7b_q4_roofline`

**Question.** On a rented NVIDIA RTX 4090, with the same frozen Q4_K_M GGUF, prompt set, sampling
parameters, context length and `llama.cpp` commit used on the M1 Max, how close does CUDA decode
get to the memory-bandwidth roofline, and how does the result compare with the M1 Max reference?

**Gate 1 status:** `pass` (3 pass / 0 warn / 0 fail) — see `gate_report.json`.
Harness commit: `66f2cfcddbcc8e34f2d89cf3fd5a9f8091e22e4d` (a pre-release development commit; clean
tree at run time, `harness_git_dirty: false` in `environment.json`). Recorded with the manifest and
summary schemas (`models[]` with one `role: primary`, `concurrency`, `load`, `measurement_window`,
`aggregation.source_statistic`).

## Runtime environment

| Item | Value |
|---|---|
| GPU | 1× NVIDIA GeForce RTX 4090 24 GB, compute capability 8.9, PCIe 4.0 x16, on a rented on-demand Linux instance |
| Host CPU / RAM | AMD Ryzen 9 5900XT 16-Core (32 vCPU), 64 GB RAM |
| OS / kernel / image | Ubuntu 24.04.5 LTS, kernel 7.0.0-42-generic; container image built from `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` (image tag recorded; registry digest not captured) |
| Driver / CUDA | NVIDIA driver 595.99.02; `nvidia-smi` reports CUDA Version 13.2 (maximum supported by the driver); toolkit used to build: `nvcc` 12.8.93 (CUDA 12.8) |
| Runtime | `llama-server` built by `tools/setup_nvidia_pod.sh` from `llama.cpp` commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`, `version: 9000 (1a03cf47f)`, binary SHA-256 `0e3c82834d223db2deff6a489b1a86d65c6bd67b911b6def1b178e802b92696e` |
| Software | Python 3.12.16, `transformers` 4.57.6, `tokenizers` 0.22.2, `huggingface_hub` 0.36.2, `jsonschema` 4.26.0 |
| Run window | Started 2026-12-19 18:35:01 UTC, ended 18:45:52 UTC (≈10.9 min) |

`environment.json` populates `hardware.cuda_version: "13.2"` from `nvidia-smi` (the driver's
maximum CUDA version), not from `nvcc`; the compile toolkit was CUDA 12.8.93 and the server log
reports `CUDA : ARCHS = 890` and one device (RTX 4090, compute capability 8.9, 24,082 MiB VRAM).

## Prediction (from `roofline_estimate.json`)

`tools/roofline_estimator.py --memory-bandwidth-gbps 1008 --context-length 512 --prompt-tokens 512 --peak-fp16-tflops 165`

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
| Idealized decode estimate | **229.1 tokens/s** | 1008 GB/s ÷ 4.400 GB/token |
| Idealized prefill rate (512 tokens) | 10,841 tokens/s (47 ms) | 2 × 7.61e9 params × 512 ÷ 165 TFLOPS |

KV-cache traffic is approximated using the initial 512-token context. The actual KV-cache read
volume increases slightly during generation as the context grows (from 512 toward 640 tokens over
128 generated tokens), so the idealized estimate is a slight overestimate. Weight traffic is
modeled at tensor level from the frozen GGUF headers: `token_embd.weight` contributes one
embedding row per token instead of the full tensor, `output.weight` (untied LM head) is included
in full, and GGUF metadata/alignment bytes (5,953,632 B) are excluded.

The primary estimate uses the RTX 4090 theoretical VRAM bandwidth of 1008 GB/s, and the Gate 1
assertion uses that frozen figure. The Vast.ai instance API metadata recorded for the rented
instance included `gpu_mem_bw: 877.7` GB/s (recorded 2026-12-19 in project run notes; raw API
response not archived). This is a platform/host-reported metadata value, not a sustained-bandwidth
measurement: no STREAM/copy benchmark was run, its derivation is not documented in our records,
and it is independent of the inference experiment. Used only as a sensitivity input (877.7 GB/s ÷
4.400 GB/token ≈ 199.5 tokens/s), it would put the measured median at ≈0.879× of that reported
estimate; this is not used in Gate 1 and the ratio is not a bandwidth-utilization or
memory-efficiency measurement.

## Measurement (five runs × five requests, two warmup requests per run)

Frozen configuration: Qwen2.5-7B-Instruct Q4_K_M split GGUF (hash-verified against
`model_lock.yaml` and `model_manifest.json` before launch), `llama-server` 9000 (`1a03cf47f`)
CUDA build, 29/29 layers offloaded to the GPU (`-ngl 99`), `-c 2048`, `-t 6 -tb 6`, one slot,
`load.pattern: sequential`, `concurrency: 1`, greedy decoding (`temperature 0`, `top_p 1`,
`top_k 40`, `seed 0`), `ignore_eos: true` so every request emitted exactly 128 tokens, pinned chat
template SHA-256 `cd8e9439…527f` (identical on all prompts), 512-token prompts across three
distinct prompt texts, `cache_prompt: false`.

| Metric | Value | Notes |
|---|---:|---|
| Run-level median decode rate (`decode_tokens_per_sec_median`) | **175.41 tokens/s** | median of five run medians (175.32–175.43) |
| Per-run decode rate (`decode_tokens_per_sec`) | 175.32–175.43 tokens/s | median per-request rate `(N − 1) / (t_last − t_first)` within each run |
| Run-level median TPOT (`tpot_median_ms`) | 5.70 ms | reciprocal of 175.41 tokens/s |
| Run-level p95 of run medians (`tpot_p95_ms`) | 5.70 ms | across runs, not request-level p95 (`p95_basis: runs`) |
| TTFT (`ttft_p50_ms` per run; `ttft_median_ms`) | 68.98 ms | includes prefill, queueing, first-token emit; run-level p95 69.37 ms (run range 68.45–69.41 ms) |
| Aggregate throughput (`throughput_tokens_per_sec_median`) | 161.53 tokens/s | 640 output tokens ÷ `measurement_window.duration_s` (run range 161.39–161.62; window ≈ 3.96 s) |
| CV of `decode_tokens_per_sec` across runs | 0.026% | target ≤ 5% (warn); population `runs` |
| CV of TPOT across runs | 0.026% | population `runs` |
| CV of TTFT across runs | 0.56% | population `runs` |
| CV of throughput across runs | 0.056% | population `runs` |
| Peak process RSS (max across runs) | 5.10 GB | `scope: process`, `memory_type: host_ram_rss` on the Linux host; run range 5.101–5.101 GB; includes file-backed pages of the mmap'd GGUF; not a device or whole-system measurement |
| Peak device VRAM (max across runs) | 5.36 GB of 25.76 GB | `scope: device`, `memory_type: vram`, source `nvidia-smi --query-gpu=memory.used` sampled at 1 Hz (8 samples/run); device-level across all processes; first sample 66 MB/run, peak 5,359,271,936 B in every run. Not equivalent to process RSS |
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

**Measured / idealized estimate = 175.41 / 229.1 = 0.766×** (assertion range 0.45–0.85, pass).

Measured decode is about 0.77× of the idealized 1008 GB/s first-order estimate at batch 1 —
compared with 0.544× on the M1 Max (49.46 tokens/s against 90.9 tokens/s). The ratio is measured
decode divided by the idealized estimate; it is not a bandwidth-utilization or memory-efficiency
measurement. The remaining gap is expected: the estimate assumes perfect streaming of weight
bytes, while the runtime also spends time on kernel dispatch and synchronization,
attention/scoring, sampling and imperfect memory-system utilization. A higher ratio on the
discrete GPU is consistent with a dedicated VRAM subsystem, a mature CUDA backend for this model
family and `sm_89` kernels built for this GPU.

Server-side timings reported by `llama.cpp` agree with the client view: run 1, first measured
request reports prompt evaluation 40.4 ms for 512 tokens (12,672 tokens/s) and generation
724.2 ms for 128 tokens (176.75 tokens/s, 5.66 ms/token), against client-observed TTFT 69.8 ms
and decode 175.41 tokens/s. Prefill is in the same range as the crude compute estimate above
(47 ms / 10,841 tokens/s); the estimator ignores attention quadratic cost and memory time and
uses a single nominal TFLOPS figure, so agreement here is order-of-magnitude, not a second gate.

Memory readings are consistent with a model resident in VRAM and not swapping during measured
requests: device VRAM peaked at 5.36 GB (first sample 66 MB before load) on a 24 GB card, while
host process RSS peaked at 5.10 GB — separate measurements with different scopes that must not
be summed or presented as equivalent. The host telemetry summary also reports a system-wide peak
swap occupancy of ~0.94 GB; the harness does not attribute that to `llama-server`, and the
device VRAM and RSS readings show the model resident.

## Cross-hardware comparison (same frozen GGUF, prompts, sampling and commit)

| Metric | Apple M1 Max 32 GB (`m1max_qwen7b_q4_roofline`) | RTX 4090 24 GB (`h1n_rtx4090_qwen7b_q4_roofline`) |
|---|---:|---:|
| Runtime | `llama.cpp` 9000 (`1a03cf47f`), Metal, 29/29 layers offloaded | Same commit, CUDA build (`GGML_CUDA=ON`, `sm_89`), 29/29 layers offloaded |
| Idealized decode estimate (GB/s used) | 90.9 tokens/s (400 GB/s theoretical unified memory) | 229.1 tokens/s (1008 GB/s theoretical VRAM) |
| Run-level median decode | 49.46 tokens/s | 175.41 tokens/s (3.55× the M1 Max median) |
| Measured / idealized estimate | 0.544× | 0.766× |
| Run-level median TTFT | 966.81 ms | 68.98 ms |
| Run-level median TPOT | 20.22 ms | 5.70 ms |
| Run-level median aggregate throughput | 36.15 tokens/s | 161.53 tokens/s |
| Peak memory | 5.04 GB process RSS (unified memory) | 5.10 GB host process RSS **and** 5.36 GB device VRAM (not equivalent) |
| CV of decode across runs | 0.33% | 0.026% |

The comparison holds the model, tokenizer/chat template, prompt and generation lengths, sampling,
context length and runtime commit fixed. Host CPU differs (M1 Max 10-core CPU vs Ryzen 9 5900XT
32 vCPU) while the configured thread counts stay `-t 6 -tb 6`; memory architectures differ (unified
vs discrete VRAM + host RAM), and power/thermal conditions are not measured here (the rented
instance exposed no thermal telemetry). The 3.55× figure is therefore a result for these two
recorded configurations and this single-stream, 512-prompt/128-generation workload — not a general
speedup claim.

## What the result does not say (limitations)

- Evidence applies only to the recorded RTX 4090 host and configuration (see `environment.json`
  and the run manifests), this driver/CUDA build, this Q4_K_M split GGUF, batch 1, 512-token
  prompts, 128 generated tokens and `-c 2048`. Other hosts or instances, other RTX 4090s, other
  GPUs, quantizations, context lengths or runtimes are not implied to match.
- The run is on a shared datacenter GPU; no GPU power, clock or thermal telemetry was captured.
  Device VRAM is `nvidia-smi` device-level usage for all processes on the GPU, so it can include
  non-benchmark activity; the first sample (66 MB) suggests a quiet baseline, and the peak is
  consistent with the 4.68 GB model plus KV cache and compute buffers.
- `peak_memory` is process-scope RSS in host RAM, not device VRAM and not a whole-system figure;
  it is not directly comparable to the M1 Max's unified-memory process RSS.
- `hardware.cuda_version` records the driver-reported CUDA version (13.2) from `nvidia-smi`; the
  compile toolkit was CUDA 12.8.93. Do not read 13.2 as the toolkit used to build `llama-server`.
- Weight traffic is modeled at tensor level from the checked-in `gguf_tensor_profile.json` (one
  embedding row per token, `output.weight` read in full, all other tensors read once; GGUF
  metadata/alignment excluded); KV traffic is approximated at the initial 512-token context
  (actual KV read volume grows slightly as generation extends the context), so 229.1 tokens/s is
  a first-order estimate. It uses theoretical 1008 GB/s rather than the host-reported 877.7 GB/s,
  which is shown only as an unverified sensitivity check. Measured / idealized estimate is not a
  bandwidth-utilization or memory-efficiency measurement.
- The estimator is for dense models only. Mixture-of-experts models need active-vs-total
  parameter and residency accounting; no MoE claim is made here.
- At batch > 1 weights are reused across sequences and aggregate throughput can exceed the
  single-stream roofline until compute or KV traffic dominates (see `roofline_estimate.json`);
  no concurrency measurement is part of this bundle, and vLLM serving is not measured here.
- The historical run used a container image built from
  `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`; the image tag was recorded but the registry
  digest was not captured because immutable-digest capture was added to the harness after
  this run. The bundle's `environment.json` predates the `container` field; future container
  runs must record a resolved `sha256:` image digest and fail fast without one.
- The bundle was produced during pre-release development; the recorded commit and dependency
  versions are in `environment.json` and the run manifests. Re-running uses the current harness
  and should give equivalent results within run-to-run variation.

## Reproduce

Run the benchmark first on the GPU host: `--overwrite` replaces the bundle directory, so generate
the roofline estimate and chart after the runner finishes. The committed bundle's `gate_report.json`
is the one written by the runner on the instance; re-running `gate.py` rewrites its timestamp.

```bash
# on the GPU host (see docs/nvidia_reproduction_runbook.md for full pre-flight)
python3 benchmarks/benchmark_runner.py --config benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml
python3 tools/roofline_estimator.py --memory-bandwidth-gbps 1008 --context-length 512 \
  --prompt-tokens 512 --peak-fp16-tflops 165 \
  --json-out benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/roofline_estimate.json
# back on the host
python3 tools/plot_roofline.py h1n_rtx4090_qwen7b_q4_roofline
python3 benchmarks/gate.py benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline
```

Files: `experiment_config.yaml`, `resolved_config.json`, `environment.json`,
`runs/*/run_manifest.json` (×5), `runs/*/requests.jsonl` (25 measured requests),
`runs/*/warmup_requests.jsonl`, `runs/*/telemetry.jsonl`, `runs/*/telemetry_summary.json`,
`runs/*/server.log`, `runs.jsonl`, `experiment_summary.json`, `gate_report.json`,
`roofline_estimate.json`, `chart.png`, this file.

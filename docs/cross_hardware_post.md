# One model, two GPUs, the same llama.cpp commit: what 49.46 vs 175.41 tokens/s actually measures

*Can the same Qwen2.5-7B-Instruct model, prompt set, sampling settings and pinned `llama.cpp`
commit give a fair comparison between an Apple M1 Max and an NVIDIA RTX 4090? We ran the
experiment, compared both GPUs against idealized memory-bandwidth estimates, and committed the raw
artifacts so you can check the arithmetic and rerun it on your own hardware.*

*This post is part of the companion repository for the course **Local LLM Inference Optimization
& Performance Engineering** — NVIDIA & Apple Silicon: Benchmarking, Quantization, CUDA, Metal,
llama.cpp, MLX, Ollama, vLLM and Production Serving. Code is Apache-2.0; course content is
CC BY-NC-SA 4.0.*

**Repository:** [`https://github.com/Arunes007/local-llm-performance-engineering`](https://github.com/Arunes007/local-llm-performance-engineering) · **Release:** [`v0.1.0`](https://github.com/Arunes007/local-llm-performance-engineering/tree/v0.1.0)

## The short version

| Metric (batch 1, 512-token prompt, 128 generated tokens) | Apple M1 Max 32 GB | NVIDIA RTX 4090 24 GB |
|---|---:|---:|
| Runtime | `llama.cpp` `9000 (1a03cf47f)`, Metal, 29/29 layers offloaded | Same commit, CUDA build (`GGML_CUDA=ON`, `sm_89`), 29/29 layers offloaded |
| Idealized memory-bandwidth estimate | 90.9 tokens/s (400 GB/s theoretical) | 229.1 tokens/s (1008 GB/s theoretical) |
| **Measured decode median (5 runs)** | **49.46 tokens/s** | **175.41 tokens/s** |
| **Measured / idealized estimate** | **0.544×** | **0.766×** |
| TTFT (run-level median) | 966.81 ms | 68.98 ms |
| TPOT (run-level median) | 20.22 ms | 5.70 ms |
| Aggregate throughput (run-level median) | 36.15 tokens/s | 161.53 tokens/s |
| CV of decode across runs | 0.33% | 0.026% |
| Memory measurement (different scopes; see Memory below) | Peak process RSS: 5.04 GB; unified-memory system | Peak host process RSS: 5.10 GB **and** separately sampled device-wide VRAM: 5.36 GB |

On these two recorded configurations, decode is **3.55×** faster on the RTX 4090. More
interesting than the speed ratio is the gap to the idealized estimate: measured decode is 0.766×
of the first-order estimate on the CUDA build and 0.544× on the Metal build. Those ratios are
measured decode divided by an idealized estimate — not bandwidth-utilization or memory-efficiency
measurements. The rest of this post explains what was held constant, how the estimate is computed,
and why neither number is a general speedup claim.

![M1 Max roofline and repeated-run chart](../benchmarks/results/m1max_qwen7b_q4_roofline/chart.png)

![RTX 4090 roofline and repeated-run chart](../benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/chart.png)

## Why a roofline?

At batch 1, generating each token means reading the model weights (plus the KV cache) from
memory. The arithmetic is deliberately simple:

- Frozen Q4_K_M split GGUF: **4,683,073,632 bytes** on disk (4.683 GB, both files together), of
  which **4,677,120,000 bytes** are tensor data across 339 tensors; the remaining 5,953,632 bytes
  are GGUF metadata and alignment padding that are not read per token.
- Weight traffic per decoded token: **4,370,560,992 bytes**. The embedding tensor
  `token_embd.weight` (306,561,024 bytes) contributes only one Q4_K row (2,016 bytes) per token,
  while the untied output projection `output.weight` (447,068,160 bytes, 10.23% of weight traffic)
  and all other tensors are read in full once per token. The checked-in deterministic profile
  `gguf_tensor_profile.json` (derived read-only from the frozen GGUF headers and tied to the
  manifest SHA-256) is validated by the estimator.
- KV cache at the initial 512-token context: 2 (K,V) × 28 layers × 4 KV heads × 128 head_dim ×
  2 bytes = **57,344 bytes/token**; at 512 tokens that is 29,360,128 bytes (28.0 MiB).
- Bytes read per decoded token at that context: 4,370,560,992 + 29,360,128 =
  **4,399,921,120 bytes** (4.400 GB). The KV share at this context length is only about 0.67%.

Dividing theoretical memory bandwidth by bytes per token gives an idealized decode estimate:

| | Apple M1 Max | NVIDIA RTX 4090 |
|---|---:|---:|
| Theoretical bandwidth used | 400 GB/s (unified memory) | 1008 GB/s (VRAM) |
| Idealized decode estimate (theoretical GB/s ÷ 4.400 GB/token) | 90.9 tokens/s | 229.1 tokens/s |
| Measured median | 49.46 tokens/s | 175.41 tokens/s |
| Measured / idealized estimate (frozen 1008 GB/s figure) | 0.544× | 0.766× |

Both inputs to this calculation remain approximations. KV-cache traffic is approximated using the
initial 512-token context. The actual KV-cache read volume increases slightly during generation as
the context grows (from 512 toward 640 tokens over 128 generated tokens), so the true KV traffic is
slightly higher and the idealized estimate slightly lower than shown. Weight traffic is modeled at
tensor level from the GGUF headers (one embedding row per token; output projection read in full;
GGUF metadata/alignment excluded) rather than from raw file size. The estimate uses theoretical
bandwidth, not a sustained-bandwidth benchmark, and remains first-order.

The estimator is intentionally simple: it uses tensor-level weight traffic and the theoretical
bandwidth, not a sustained-bandwidth benchmark. The primary ratios in this post and the frozen
Gate 1 assertion both use the theoretical bandwidth declared in the config (400 GB/s and 1008 GB/s).

### Sensitivity check: host-reported 877.7 GB/s (not a measurement)

The Vast.ai instance API metadata recorded for the rented RTX 4090 instance included
`gpu_mem_bw: 877.7` GB/s (recorded 2026-12-19 in the project run notes; a raw API response was
not archived). This is a host/platform-reported metadata value, not a sustained memory-bandwidth
measurement: we ran no STREAM or copy benchmark, the platform's derivation procedure is not
documented in our records, and the value was not independently verified. It is independent of
the LLM inference experiment (it came from marketplace metadata, not runtime telemetry).

Used only as a sensitivity input, 877.7 GB/s ÷ 4.400 GB/token ≈ 199.5 tokens/s, which would put
the measured median at ≈0.879× of that reported estimate. That ratio is measured decode divided by
an idealized estimate, not a bandwidth-utilization or memory-efficiency measurement; it is not used
in Gate 1 and is not a substitute for the primary 1008 GB/s theoretical comparison.

## What was held constant

The comparison is only meaningful because the workload and artifact are frozen:

```yaml
model: Qwen/Qwen2.5-7B-Instruct @ a09a35458c702b33eeacc393d103063234e8bc28
gguf: Qwen/Qwen2.5-7B-Instruct-GGUF @ bb5d59e06d9551d752d08b292a50eb208b07ab1f (Q4_K_M, 2 split files, 4,683,073,632 B)
tokenizer: a09a35458c702b33eeacc393d103063234e8bc28 (chat template SHA-256 cd8e9439…527f)
runtime: llama.cpp @ 1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e (version 9000; Metal on macOS, CUDA sm_89 on RTX 4090)
workload: 512-token prompts × 3; 128 generated tokens; batch 1; concurrency 1; context 2048
sampling: temperature 0, top_p 1, top_k 40, seed 0, ignore_eos true, cache_prompt false
protocol: 5 runs; 2 warmup + 5 measured requests per run (sequential)
```

- **Model:** `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`, official
  two-file split GGUF from `Qwen/Qwen2.5-7B-Instruct-GGUF` @
  `bb5d59e06d9551d752d08b292a50eb208b07ab1f`, Q4_K_M. Every run verifies file sizes and SHA-256
  hashes against `model_lock.yaml` and `model_manifest.json`; a mismatch aborts before launch.
- **Tokenizer and chat template:** pinned tokenizer revision; chat-template SHA-256
  `cd8e9439…527f`; every prompt verified at exactly 512 tokens against the runtime `/tokenize`
  endpoint.
- **Runtime:** `llama.cpp` commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e` (`version: 9000`) on
  both sides — Homebrew Metal build on macOS (the historical bundle; `tools/setup_macos.sh` builds
  the same commit from source), and a CUDA build compiled with
  `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` on the RTX 4090.
- **Workload:** same three prompt texts, 512 prompt tokens, 128 generated tokens, greedy decoding
  (`temperature 0`, `top_p 1`, `top_k 40`, `seed 0`), `ignore_eos: true`, context size 2048,
  `cache_prompt: false`, batch 1, sequential requests (`concurrency: 1`), 6 threads (`-t 6 -tb 6`).
- **Protocol:** 5 runs per machine; each run has 2 unmeasured warmups followed by 5 measured
  requests. Output determinism held: outputs were identical for each prompt across all runs.
- **Gates:** each experiment declares assertions and writes a `gate_report.json`. Both bundles
  pass Gate 1 with 3 pass / 0 warn / 0 fail. The decode / idealized estimate assertion ranges are
  0.45–0.75 for the M1 Max and 0.45–0.85 for the RTX 4090; the declared TPOT CV assertion warns
  above 5%.

The run protocol, manifest schema and metric definitions are part of the repository. TTFT is
measured from request dispatch to the first content-bearing SSE chunk (includes queueing and
prefill). TPOT is computed per request from per-token arrival timestamps, and run-level medians
and p95s aggregate per-run statistics — never request-level p95s. Schema validation rejects
mismatched populations.

## What the numbers show

**Roofline comparison.** Both machines are strongly memory-bound at batch 1, as expected for a 7B
Q4_K_M model with a short context. Measured decode is closer to the idealized first-order estimate
on the RTX 4090 (0.766× vs 0.544×). That is consistent with a dedicated VRAM subsystem and a
mature CUDA backend with `sm_89` kernels built for this GPU; the M1 Max shares a 400 GB/s
unified-memory subsystem across CPU and GPU, and Metal kernel/runtime overheads leave a larger
residual. The roofline model does not identify which overhead dominates; it only tells us how far
measured decode sits from a first-order estimate.

**Run-to-run stability.** The repeated runs were tightly clustered: per-run decode medians ranged
from 49.38–49.73 tokens/s on the M1 Max (CV 0.33%) and 175.32–175.43 tokens/s on the RTX 4090
(CV 0.026%). Low variance does not mean the result generalizes to other workloads; it means this
harness measured a stable operating point on each recorded configuration. The right-hand panel of
each chart above plots these individual run medians; the same values are tabulated here:

| Run | M1 Max decode (tokens/s) | RTX 4090 decode (tokens/s) |
|---|---:|---:|
| 1 | 49.73 | 175.41 |
| 2 | 49.46 | 175.43 |
| 3 | 49.38 | 175.42 |
| 4 | 49.39 | 175.36 |
| 5 | 49.69 | 175.32 |
| **Median** | **49.46** | **175.41** |
| Range | 49.38–49.73 | 175.32–175.43 |
| CV across runs | 0.33% | 0.026% |

**TTFT and aggregate throughput.** TTFT (966.81 ms vs 68.98 ms) includes prefill of 512 prompt
tokens; it is not just decode speed. Decode rate measures only token generation, while aggregate
throughput covers the full measurement window, including prompt processing and gaps between
requests:

```text
request 1: [ prefill 512 tokens -> first token ][ decode 127 more tokens ][ gap ]
request 2: [ prefill 512 tokens -> first token ][ decode 127 more tokens ][ gap ] ...
measurement window: |<------------ 5 measured requests, 640 output tokens ------------>|

decode tokens/s      = per-request generation rate (excludes prefill and gaps)
throughput tokens/s  = 640 output tokens / total measurement-window duration
```

`llama.cpp`'s own server log for run 1 reports prompt evaluation of 957.7 ms on the M1 Max and
40.4 ms on the RTX 4090, with generation rates of 50.11 and 176.75 tokens/s respectively — close
to client-side observations. Aggregate throughput over the whole measurement window is lower
than the decode-only rate (36.15 vs 49.46 tokens/s on the M1 Max; 161.53 vs 175.41 tokens/s on
the RTX 4090) because the window also includes prompt processing and gaps between requests.

**Memory.** Memory measurements use different scopes on the two systems and must not be read as
equivalent:

| Hardware | Memory measurement |
|---|---|
| Apple M1 Max 32 GB | Peak process RSS (5.04 GB); unified-memory system |
| NVIDIA RTX 4090 24 GB | Peak host process RSS (5.10 GB) and separately sampled device-wide VRAM (5.36 GB) |

The M1 Max figure is the peak process RSS of `llama-server` in unified memory. On the RTX 4090,
host process RSS peaked at 5.10 GB, while `nvidia-smi` device VRAM usage (`memory.used`, sampled
at 1 Hz; first sample 66 MB) peaked at 5.36 GB. Those RTX figures have different scopes — host
process memory vs device-wide usage across all processes — and must not be added or treated as
equivalent. Both are consistent with the 4.68 GB model plus KV cache and runtime buffers
resident without swapping during measured requests.

## What this does not say

This is evidence for **two recorded configurations and one workload**, not a general benchmark
of Apple Silicon versus NVIDIA:

- **One host each.** The M1 Max is a 32 GB MacBookPro18,2 on macOS 27.2.1. The RTX 4090 is a
  rented on-demand Linux instance with an AMD Ryzen 9 5900XT 32 vCPU host CPU, 64 GB RAM,
  Ubuntu 24.04.5, NVIDIA driver 595.99.02, and `llama.cpp` compiled with CUDA 12.8.93 (`nvcc`).
  `hardware.cuda_version` records `13.2` because that is what `nvidia-smi` reports as the
  driver's maximum supported CUDA version; it is not the toolkit used to compile the server.
- **Container image provenance.** The RTX 4090 run used a container image built from
  `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`; the image tag was recorded but the registry digest
  was not captured (the historical bundle predates container digest capture). Future container
  runs record a resolved `sha256:` digest in `environment.json` and fail fast without one.
- **No thermal or power telemetry.** The rented instance did not expose GPU thermal/power
  telemetry, and neither side has controlled clock or power measurements in this bundle.
- **One workload.** Batch 1, 512-token prompts, 128 generated tokens, context 2048, Q4_K_M. Other
  quantizations, context lengths, concurrency levels or runtimes may change the picture. At batch
  > 1 weights are reused across sequences and aggregate throughput can exceed the single-stream
  roofline.
- **Roofline idealizations.** Weight traffic is modeled at tensor level from the checked-in GGUF
  tensor profile (one embedding row per token, `output.weight` read in full, all other tensors read
  once; GGUF metadata/alignment excluded); KV-cache traffic is approximated at the initial
  512-token context, and actual KV-cache read volume grows slightly during generation as context
  grows. Theoretical bandwidth is not a measured copy bandwidth; the estimator is for dense models
  only (not MoE). The measured / idealized estimate ratios are first-order comparisons, not
  bandwidth-utilization or memory-efficiency measurements. The host-reported 877.7 GB/s value is
  shown only as an unverified sensitivity check, not used in Gate 1.
- **Shared datacenter GPU.** Device VRAM is device-level across all processes; the 66 MB first
  sample suggests a quiet baseline, but the host is not a dedicated lab machine.
- **Clean-checkout verification, not independent replication.** A detached clean worktree on the
  same M1 Max setup reran the procedure and passed Gate 1 with 49.33 tokens/s (−0.27% vs the
  committed 49.46), 0.543× of the idealized estimate and CV 1.22%. This is a second execution of
  the procedure on the same M1 Max — a reproducibility signal, not independent external
  reproduction on another machine or by another party. The committed bundle remains the canonical reference. Both
  bundles record the harness commit used at run time in their `environment.json`; those commits
  predate the single public release commit.

## Reproduce it or run it on your hardware

Everything is in the repository:

- M1 Max bundle: [`benchmarks/results/m1max_qwen7b_q4_roofline/`](../benchmarks/results/m1max_qwen7b_q4_roofline/) —
  [`interpretation.md`](../benchmarks/results/m1max_qwen7b_q4_roofline/interpretation.md)
- RTX 4090 bundle: [`benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/`](../benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/) —
  [`interpretation.md`](../benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/interpretation.md)
- Model lock: [`model_lock.yaml`](../model_lock.yaml) and
  [`model_manifest.json`](../model_manifest.json)
- Harness and clean-checkout procedure: [`README.md`](../README.md)
- NVIDIA GPU reproduction runbook: [`docs/nvidia_reproduction_runbook.md`](nvidia_reproduction_runbook.md)
- Hardware coverage (tested vs untested): [`docs/hardware_matrix.md`](hardware_matrix.md)

Each bundle contains the experiment config, environment record, five run directories with
schema-validated `run_manifest.json`, raw request logs, warmup logs, telemetry, server logs,
`experiment_summary.json`, `gate_report.json`, `roofline_estimate.json`, `chart.png` and the
interpretation notes. A full RTX 4090 reproduction — instance start to teardown — took about
11 minutes.

> **Warning — `--overwrite` replaces the committed reference bundle in place**, including its
> `chart.png` and `interpretation.md`. Work in a fresh clone/worktree, or back up the bundle
> first:
>
> `cp -R benchmarks/results/<experiment_id> /tmp/<experiment_id>.reference-backup`

The core reproduction loop is:

```bash
python3 -m unittest discover -s tests -t .   # 69 tests, no GPU required
python3 tools/derive_gguf_tensor_profile.py --check

# On an Apple Silicon Mac (Metal build of the pinned commit; --overwrite replaces the bundle in place):
python3 benchmarks/benchmark_runner.py --config benchmarks/configs/m1max_qwen7b_q4_roofline.yaml --overwrite

# On an NVIDIA GPU host (pinned CUDA build; see docs/nvidia_reproduction_runbook.md):
python3 benchmarks/benchmark_runner.py --config benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml --overwrite

# After the runner finishes, regenerate the roofline estimate and chart (commands in README.md),
# then restore or rewrite the interpretation notes before committing a reproduced bundle.
```

**Have other hardware?** If you have a different Mac (M1/M2/M3/M4, Pro/Max/Ultra) or NVIDIA GPU
(RTX 3090/4080/5090, data-center cards, etc.), open a **Hardware reproduction / methodology
question** issue in this repository with your hardware details. Reproductions on new
configurations are how the untested rows in the hardware matrix become evidence — and how we
check whether the roofline residual generalizes. If you have a methodological question or
critique of the procedure, open an issue too; substantive questions are welcome.

## Notes

- This is the `v0.1.0` artifact release: a benchmark harness and two reference bundles. Nothing here
  guarantees a speedup on other hardware or workloads.
- The measured values and tensor profile use the same frozen Q4_K_M GGUF on both machines (the
  canonical cross-hardware artifact). Future runtime or quantization comparisons (Ollama, MLX
  4-bit, AWQ INT4, vLLM) will be reported separately and will document artifact differences
  (separately pinned, non-byte-identical quantized artifacts) rather than presenting them as pure
  runtime effects; v0.1.0 implements only the `llama_cpp` adapter.
- Repository code is Apache-2.0; course content is CC BY-NC-SA 4.0. Model weights are not
  redistributed; see the upstream model licence.
- The companion repository is the source of truth. All numbers above come from the committed
  bundles listed in this post.

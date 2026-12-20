# Local LLM Inference Optimization & Performance Engineering

Companion repository for the course *Local LLM Inference Optimization & Performance
Engineering* — *NVIDIA & Apple Silicon: Benchmarking, Quantization, CUDA, Metal, llama.cpp, MLX,
Ollama, vLLM and Production Serving*. The repository holds the benchmark harness, experiment
configurations, reference result bundles, and reproducibility documentation.

**Release:** v0.1.0 (2026-12-20; see [`CHANGELOG.md`](CHANGELOG.md)).
The harness (frozen `model_lock.yaml`, `models[]` / `load` / `measurement_window` schemas,
decode/throughput metrics) is implemented and covered by unit tests. Two gated result bundles are
committed (`gate_report.json`: `pass`): the M1 Max bundle (`m1max_qwen7b_q4_roofline`,
49.46 tokens/s, 0.544× of the idealized estimate) and the RTX 4090 bundle
(`h1n_rtx4090_qwen7b_q4_roofline`, 175.41 tokens/s, 0.766× of the idealized estimate), both
recorded on 2026-12-19 UTC. Every bundle under `benchmarks/results/` has a `gate_report.json` with
status `pass` or a documented `warn`, and validates against the current schemas. v0.1.0 implements
only the `llama_cpp` adapter; the Ollama, MLX and vLLM adapters are planned, not implemented.

## Headline results

Same frozen Q4_K_M split GGUF, prompt set, sampling parameters, context length and `llama.cpp`
commit (`1a03cf47f`, `version: 9000`); batch 1, 512-token prompts, 128 generated tokens, 5 runs ×
5 measured requests + 2 warmups.

| Metric | Apple M1 Max 32 GB | NVIDIA RTX 4090 24 GB |
|---|---:|---:|
| Median decode (`decode_tokens_per_sec`) | 49.46 tokens/s | 175.41 tokens/s |
| Idealized decode estimate (first-order) | 90.9 tokens/s | 229.1 tokens/s |
| Measured / idealized estimate | 0.544× | 0.766× |
| Median TTFT | 966.81 ms | 68.98 ms |
| Median aggregate throughput | 36.15 tokens/s | 161.53 tokens/s |
| CV of decode across runs | 0.33% | 0.026% |
| Gate 1 | pass (3/0/0) | pass (3/0/0) |
| Reference bundle | [`benchmarks/results/m1max_qwen7b_q4_roofline/`](benchmarks/results/m1max_qwen7b_q4_roofline/interpretation.md) | [`benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/`](benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/interpretation.md) |

The ratio is measured decode divided by the idealized first-order estimate; it is not a
bandwidth-utilization or memory-efficiency measurement. Weight traffic is modeled at tensor level
from the checked-in `gguf_tensor_profile.json` (one embedding row per token, `output.weight`
included in full, GGUF metadata/alignment excluded). These are results for two recorded
configurations and one workload, not a general speedup claim; see the bundle `interpretation.md`
files and [`docs/hardware_matrix.md`](docs/hardware_matrix.md). The cross-hardware write-up is
[`docs/cross_hardware_post.md`](docs/cross_hardware_post.md).

## Pinned primary model

One primary model is frozen for every cross-hardware comparison. The human-readable lock record is
`model_lock.yaml`; the machine-verified record is `model_manifest.json` (see `docs/model_freeze.md`).
Before every run, `benchmark_runner.py` cross-checks `model_lock.yaml` against
`model_manifest.json` and verifies every required file's size and SHA-256 on disk; any mismatch
aborts the run.

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` (Apache-2.0) |
| Default artifact | Official GGUF `Qwen/Qwen2.5-7B-Instruct-GGUF` @ `bb5d59e06d9551d752d08b292a50eb208b07ab1f`, **Q4_K_M**, split into two parts (4,683,073,632 bytes total) |
| Chat template | SHA-256 `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` (2,507 chars) |
| KV geometry | 28 layers, 4 KV heads, head_dim 128, FP16 KV = 57,344 bytes/token (56 KiB/token) |

Weights and tokenizer files are never committed (`.gitignore`). `benchmarks/benchmark_runner.py`
cross-checks `model_lock.yaml` against `model_manifest.json`, then verifies file sizes and SHA-256
hashes from `model_manifest.json` before every experiment; any mismatch aborts.

Comparison distinctions are preserved in every bundle. All configurations use the same base model
and tokenizer revision (`Qwen/Qwen2.5-7B-Instruct` @ `a09a3545…`); the official Q4_K_M split GGUF
is the canonical cross-hardware artifact, used identically on the tested M1 Max and RTX 4090.
Planned MLX 4-bit and AWQ INT4 rows use separately pinned, explicitly documented, non-byte-identical
artifacts (different quantization formats) and are not pure runtime comparisons; vLLM
production-serving measurements may use the pinned AWQ INT4 artifact and are reported separately
from the primary cross-hardware row.

### Obtaining the model locally

The scripted path downloads every frozen artifact at its pinned revision into `models/` and
verifies sizes and SHA-256 hashes (safe to re-run; valid files are skipped):

```bash
python3 tools/fetch_model.py --model-dir models
```

Equivalent manual download:

```bash
mkdir -p models/tokenizer
# Two-part GGUF (official Qwen release)
curl -L -C - -o models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
curl -L -C - -o models/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf \
  https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/bb5d59e06d9551d752d08b292a50eb208b07ab1f/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
# Pinned tokenizer files
for f in tokenizer.json tokenizer_config.json config.json generation_config.json; do
  curl -L -o "models/tokenizer/$f" \
    "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/a09a35458c702b33eeacc393d103063234e8bc28/$f"
done
```

Hashes are checked automatically on the next run; `model_manifest.json` is the source of truth.
To stage weights outside the checkout (e.g. on a separate GPU host), set
`LLM_PERF_MODEL_DIR` (default `models/`), `LLM_PERF_MODEL_MANIFEST` (default `model_manifest.json`)
and/or `LLM_PERF_MODEL_LOCK` (default `model_lock.yaml`):

```bash
export LLM_PERF_MODEL_DIR=/workspace/models
```

## Tested environment (M1 Max)

| Component | Version / value |
|---|---|
| Hardware | MacBookPro18,2 — Apple M1 Max, 32 GB unified memory, 32-core GPU |
| OS | macOS 27.2.1 |
| Python | 3.11.15 (Miniconda) |
| Python packages | `transformers`, `tokenizers`, `psutil`, `PyYAML`, `jsonschema`, `requests` |
| Runtime | `llama-server` from Homebrew `llama.cpp` 1.2.0, build `version: 9000 (1a03cf47f)`, Metal enabled (historical reference bundle) |
| Runtime pinning | `runtime.binary` in config; binary SHA-256 and full version output recorded in `environment.json` of each experiment bundle. `tools/setup_macos.sh` builds the same commit from source for reproduction; a source build may have a different binary SHA-256 |

Results on this configuration are evidence only for this configuration. Other Macs and NVIDIA GPUs
are not implied to produce the same results; see `docs/hardware_matrix.md`.

### Tested NVIDIA configuration (RTX 4090)

| Component | Version / value |
|---|---|
| Hardware | NVIDIA GeForce RTX 4090 24 GB on a rented on-demand Linux instance; AMD Ryzen 9 5900XT 32 vCPU host, 64 GB RAM; Ubuntu 24.04.5, driver 595.99.02, `nvidia-smi` CUDA 13.2, `nvcc` 12.8.93 |
| OS image | Container image built from `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` (image tag recorded; registry digest not captured — this historical run predates container digest capture) |
| Runtime | `llama-server` built from `llama.cpp` commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e` with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` by `tools/setup_nvidia_pod.sh`; `version: 9000 (1a03cf47f)`, binary SHA-256 `0e3c8283…92696e` |
| Runbook | [`docs/nvidia_reproduction_runbook.md`](docs/nvidia_reproduction_runbook.md) (pre-flight, staging, build, run, gate inspection, teardown) |
| Experiment config | [`benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml`](benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml) — same workload/sampling as `m1max_qwen7b_q4_roofline` |
| Bundle / interpretation | [`benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/`](benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/interpretation.md) — 5 runs, Gate 1 `pass` (3/0/0), 175.41 tokens/s median, 0.766× idealized estimate |
| Status | **Tested** 2026-12-19 UTC (≈10.9 min run window) |

This result applies only to the recorded host, driver/CUDA build and workload. Other hosts,
RTX 4090 instances and NVIDIA GPUs are untested (`docs/hardware_matrix.md`). Future container runs
must record the resolved immutable image digest in the `container` block of `environment.json`:
the runner detects common container runtimes and fails fast if the `sha256:` digest is not supplied
via `LLM_PERF_CONTAINER_IMAGE` (see
[`docs/nvidia_reproduction_runbook.md`](docs/nvidia_reproduction_runbook.md)).

## Repository layout

```
model_lock.yaml            # frozen primary-model lock record (hashes, revisions, licence, notes)
model_manifest.json        # machine-verified model/tokenizer/artifact freeze record
gguf_tensor_profile.json   # deterministic GGUF tensor profile derived read-only from frozen headers
benchmarks/
  benchmark_runner.py      # runner: verify model lock, launch llama-server, warmup+measure, write manifests
  benchmark_config.yaml    # global defaults merged into every experiment config
  configs/<experiment_id>.yaml
  prompts/*.jsonl          # fixed-length prompt sets rendered with the pinned chat template
  adapters/base.py         # adapter interface (v0.1.0 implements llama_cpp only; Ollama/MLX/vLLM planned)
  adapters/llama_cpp.py    # llama-server /completion streaming adapter
  metrics.py               # TTFT, TPOT, decode_tokens_per_sec, throughput_tokens_per_sec, percentiles, CV
  manifest.py              # provenance, model lock/manifest verification, hardware capture, hashes, git state
  telemetry.py             # process RSS + system memory + pmset thermal + NVIDIA device VRAM sampler
  summarize_runs.py        # builds experiment_summary.json (aggregation source statistics, CV across runs)
  gate.py                  # evaluates declared assertions into gate_report.json
  schema_validation.py     # JSON Schema validation plus load/window and summary semantic checks
  results/<experiment_id>/ # reference bundle (config, runs, summary, gate report, logs, chart, notes)
schemas/                   # run_manifest, experiment_summary, gate_report schemas
tools/
  derive_gguf_tensor_profile.py  # derives/validates gguf_tensor_profile.json from frozen GGUF headers
  roofline_estimator.py    # tensor-level weight traffic + idealized memory-bandwidth / compute estimate
  plot_roofline.py         # chart generator for roofline reference bundles
  make_prompt_set.py       # regenerates exact-token prompt sets
  fetch_model.py           # downloads/verifies frozen model artifacts at pinned revisions
  setup_macos.sh           # builds the pinned Metal llama-server (commit 1a03cf47f) on macOS
  setup_nvidia_pod.sh      # builds the pinned CUDA llama-server (commit 1a03cf47f) on an NVIDIA host
tests/                     # unit tests (stdlib unittest, 69 tests, no GPU needed)
models/                    # gitignored weights + pinned tokenizer
docs/
  model_freeze.md          # model freeze record (links model_lock.yaml)
  hardware_matrix.md       # tested vs untested configurations
  nvidia_reproduction_runbook.md  # NVIDIA host pre-flight, staging, build, run and teardown
  cross_hardware_post.md   # cross-hardware technical write-up
.github/
  ISSUE_TEMPLATE/hardware_reproduction.yml  # reproduction offers and methodology questions
LICENSE                    # Apache-2.0 for repository code
CHANGELOG.md               # release notes
```

## Setup

### macOS (Apple Silicon)

```bash
python3 -m venv .venv && source .venv/bin/activate   # or use an existing environment
pip install -r requirements.txt
bash tools/setup_macos.sh                            # builds pinned llama-server: version 9000 (1a03cf47f)
export PATH="$HOME/.local/src/llama.cpp/build/bin:$PATH"
```

The historical M1 Max reference bundle was recorded with the Homebrew `llama.cpp` 1.2.0 build at
the same commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`. `tools/setup_macos.sh` builds that
commit from source with Metal enabled; source builds may produce a different binary SHA-256, which
each run records in `environment.json`.

### Linux (NVIDIA GPU host)

The tested Linux path is an Ubuntu 24.04 host with an NVIDIA GPU and the CUDA devel toolkit
(`nvcc`); a container image such as `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` provides it. If
you run inside a container, resolve the immutable image digest on the host and export it before
benchmarking (`LLM_PERF_CONTAINER_IMAGE='<repo>:<tag>@sha256:<digest>'`); container runs without a
resolved digest fail fast.

```bash
# Omit `sudo` if running as root (e.g. in a container image).
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip git cmake build-essential
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 tools/fetch_model.py --model-dir /workspace/models
export LLM_PERF_MODEL_DIR=/workspace/models
# In a container, also export the resolved image digest (see the runbook):
# export LLM_PERF_CONTAINER_IMAGE='nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04@sha256:<digest>'
bash tools/setup_nvidia_pod.sh      # builds pinned llama-server: version 9000 (1a03cf47f)
export PATH=/workspace/llama.cpp/build/bin:$PATH
```

`tools/setup_nvidia_pod.sh` defaults to `CUDA_ARCH=89` (RTX 4090); set `CUDA_ARCH` for another
NVIDIA architecture and recompute the roofline from your card's bandwidth. Full host pre-flight,
staging, build, run, gate inspection and teardown steps are in
[`docs/nvidia_reproduction_runbook.md`](docs/nvidia_reproduction_runbook.md).

On a non-NVIDIA Linux host, install a pinned `llama-server` (`version: 9000 (1a03cf47f)`) and
place the model under `models/` as on macOS; CPU-only and non-4090 configurations are untested
(see [`docs/hardware_matrix.md`](docs/hardware_matrix.md)).

`requirements.txt` pins the Python packages used by the harness (`transformers`, `tokenizers`,
`Jinja2`, `psutil`, `PyYAML`, `jsonschema`, `rfc3339-validator`, `numpy`, `huggingface_hub`,
`requests`).

## Running the tests

```bash
python3 -m unittest discover -s tests -t .
```

The tests cover metric definitions, schema validation (valid and invalid artifacts, including
`models[]`, load and measurement-window constraints, and CV/p95 population restrictions), model
lock cross-checks and tamper detection, assertion evaluation, the summarizer (aggregation source
statistics and CV across runs), prompt-set token counts, GGUF tensor-profile derivation and roofline
estimation, container image digest capture/validation, and the NVIDIA path with mocked
`nvidia-smi`/server logs (no GPU required). The suite runs no benchmarks. It does not
need model weights, only the pinned tokenizer files under `models/tokenizer/` (or
`$LLM_PERF_MODEL_DIR/tokenizer/`).

## Running an experiment (clean-checkout procedure)

```bash
# 1. Unit tests
python3 -m unittest discover -s tests -t .

# 2. Fast harness smoke test (2 short runs, not a reference result)
python3 benchmarks/benchmark_runner.py --config benchmarks/configs/h0_smoke.yaml

# 3. Gated roofline experiment: measured decode vs the memory-bandwidth roofline.
#    WARNING: --overwrite replaces the committed reference bundle in place, including
#    chart.png and interpretation.md. Work in a fresh clone/worktree or back up the bundle first:
cp -R benchmarks/results/m1max_qwen7b_q4_roofline /tmp/m1max_qwen7b_q4_roofline.reference-backup
python3 benchmarks/benchmark_runner.py --config benchmarks/configs/m1max_qwen7b_q4_roofline.yaml --overwrite
python3 tools/roofline_estimator.py --memory-bandwidth-gbps 400 --context-length 512 \
  --prompt-tokens 512 \
  --json-out benchmarks/results/m1max_qwen7b_q4_roofline/roofline_estimate.json
python3 tools/plot_roofline.py
```

Committed bundles under `benchmarks/results/<experiment_id>/` are reference artifacts; the runner
refuses to overwrite an existing bundle unless `--overwrite` is passed. `--overwrite` replaces the
whole bundle directory, so regenerate the roofline estimate and chart afterwards and restore or
rewrite `interpretation.md` before committing a reproduced bundle. The `h0_smoke` output is
untracked and can be regenerated at any time.

### NVIDIA GPU path (RTX 4090)

The RTX 4090 config runs the same workload and sampling as the M1 Max roofline experiment with the
pinned CUDA build. It cannot run on the M1 Max; follow
[`docs/nvidia_reproduction_runbook.md`](docs/nvidia_reproduction_runbook.md) on the GPU host:

```bash
python3 tools/fetch_model.py --model-dir /workspace/models
export LLM_PERF_MODEL_DIR=/workspace/models
bash tools/setup_nvidia_pod.sh                    # builds /workspace/llama.cpp/build/bin/llama-server
cp -R benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline /tmp/h1n_rtx4090_qwen7b_q4_roofline.reference-backup
python3 benchmarks/benchmark_runner.py --config benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml --overwrite
python3 tools/roofline_estimator.py --memory-bandwidth-gbps 1008 --context-length 512 \
  --prompt-tokens 512 --peak-fp16-tflops 165 \
  --json-out benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/roofline_estimate.json
python3 tools/plot_roofline.py h1n_rtx4090_qwen7b_q4_roofline
python3 benchmarks/gate.py benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline
```

On a container-based host, export `LLM_PERF_CONTAINER_IMAGE` with the resolved image digest
before running (details in [`docs/nvidia_reproduction_runbook.md`](docs/nvidia_reproduction_runbook.md));
the runner fails fast if it detects a container without a resolved digest.

**Warning:** `--overwrite` replaces the committed bundle directory in place, including its
`chart.png` and `interpretation.md`. Work in a fresh clone/worktree or copy the bundle first (as
shown above); after the runner finishes, regenerate the roofline estimate and chart with the
commands above, and restore or rewrite the interpretation notes before committing a reproduced
bundle.

The runner exits `0` when all runs complete and the gate status is `pass` or `warn`, `2` when the
gate status is `fail` (recording blocked), and `1` on execution errors. Existing run directories
are protected: pass `--overwrite` to replace an experiment bundle.

### What the runner does

1. Loads `benchmarks/benchmark_config.yaml` and deep-merges the experiment config.
2. Loads `model_lock.yaml`, cross-checks it against `model_manifest.json`, verifies both GGUF parts
   and all pinned tokenizer files (size + SHA-256) and the chat-template hash; any mismatch aborts.
3. Loads the pinned tokenizer and renders every prompt in `workload.prompt_set` with the frozen
   chat template, asserting the exact token count `workload.prompt_tokens`.
4. For each repetition: starts `llama-server` (`-ngl 99`, fixed threads, `-c context_length`,
   `--no-webui`, seed), records `server.log`, samples telemetry every 0.2 s, sends
   `warmup_requests` unmeasured requests, then `requests_per_run` measured requests
   (sequentially for `concurrency: 1`, or from `concurrency` client threads as closed-loop load).
5. Writes `runs/<run_id>/run_manifest.json` (including `models[]`, `concurrency`, `load`,
   `measurement_window`), `results.jsonl`-equivalent raw request logs, `warmup_requests.jsonl`,
   `telemetry.jsonl`, `telemetry_summary.json`, `server.log`, and appends an index row to
   `runs.jsonl`.
6. Runs the summarizer (`experiment_summary.json`) and Gate 1 evaluator (`gate_report.json`).

### Measurement conventions

- **TTFT** — dispatch (`send_ns`) to arrival of the first content-bearing SSE event. Includes
  server queueing and prefill; excludes connection setup (recorded separately) and model load.
- **TPOT** — `(t_last_token − t_first_token) / (output_tokens − 1)` for one request. `llama-server`
  streams one token per content-bearing event, so the observed granularity is `client_token`
  (per-token arrival timestamps). If a runtime emits multi-token chunks, the value is labelled
  `client_chunk_approximation`; if all output arrives in one chunk, TPOT is `null` (N/A) and the
  run is schema-valid.
- **Per-request generation rate** — `(N − 1) / (t_last_token − t_first_token)`;
  `decode_tokens_per_sec` in the manifest is the median across requests in the run (reciprocal of
  `tpot_p50_ms`); null when TPOT is N/A.
- **Aggregate throughput** — `throughput_tokens_per_sec` is total measured output tokens divided by
  `measurement_window.duration_s` (`start_ns` = earliest measured request dispatch, `end_ns` = last
  token arrival across all measured requests), including queueing, prefill and gaps; for
  concurrency > 1 this is service throughput.
- **Load** — `concurrency` records the number of client workers. `load.pattern` is `sequential`
  (`concurrency: 1`) or `closed_loop` (each worker issues its next request on completion), with
  `open_loop_rate_per_s: null`; the schema also defines `open_loop` with a positive dispatch rate.
- **Percentiles and aggregation** — request-level p50/p95 use linear interpolation across measured
  requests within a run (`p95_basis: requests` in `run_manifest.json`; `p95_basis` and CV
  populations in a run manifest are restricted to `requests`/`tokens`). `experiment_summary.json`
  reports run-level median/p95 across repeated runs using `aggregation.source_statistic` (per-run
  request-level medians for TTFT/TPOT, per-run decode rate and throughput, never request p95s),
  `p95_basis: runs`, and CV population `runs`; `repetitions` must equal `len(run_ids)`.
- **Token counting** — every content-bearing chunk carries `tokens` IDs from the runtime's
  `/completion` response (`token_counting: runtime_usage`); prompt token counts come from the
  pinned tokenizer and are cross-checked with the runtime `/tokenize` endpoint (recorded in
  `runtime_config.prompt_token_checks`). `ignore_eos: true` makes every request generate exactly
  `generation_tokens`; greedy decoding (`temperature: 0`, `seed: 0`) is deterministic and the
  manifest records `deterministic_outputs_identical`.
- **Peak memory** — `peak_memory` is the `process`-scope RSS peak of `llama-server` sampled from
  `psutil` at 5 Hz (`memory_type: unified_memory` on the M1 Max host; `host_ram_rss` on an NVIDIA
  host). This includes file-backed pages of the memory-mapped GGUF. It is not a device-level or
  whole-system measurement. On NVIDIA hosts, device-level VRAM usage (`memory.used` from
  `nvidia-smi`, sampled at 1 Hz) is recorded separately in `device_memory` with `scope: device`,
  `memory_type: vram`, its source string and sample count; the two are never merged.

### Gates

Assertions are declared in each experiment config (`benchmarks/configs/<experiment_id>.yaml`)
and evaluated by `benchmarks/gate.py` into `gate_report.json`:

- `field_present` — required fields exist in every run manifest (always `fail` on missing).
- `ratio_in_range` — run-level median metric / reference within `[low, high]`.
- `value_in_range` — run-level metric within `[low, high]`.
- `relative_difference_at_most` — relative difference between the first two runs' values ≤ max.
- `cv_at_most` — run-level CV ≤ max.

`status` is `fail` if any assertion fails, `warn` if any warns, else `pass`. A `warn` is
release-acceptable only with a non-empty written `explanation` in the assertion config. Add or
revise the explanation after interpreting the measurement and re-run
`python3 benchmarks/gate.py benchmarks/results/<experiment_id>`; no benchmark rerun is needed.

### Experiment bundle layout

```
benchmarks/results/<experiment_id>/
  experiment_config.yaml     # resolved config snapshot
  resolved_config.json       # same, JSON
  environment.json           # harness git sha, model lock hash/verification, runtime binary hash/version, packages, hardware, container image reference/digest
  runs.jsonl                 # index of runs
  runs/<experiment_id>__run_01/
    run_manifest.json        # schema-validated manifest (models[] with one primary, load, measurement_window, metrics; device_memory on NVIDIA)
    requests.jsonl           # measured requests: timestamps, token counts, TTFT/TPOT, output text
    warmup_requests.jsonl    # unmeasured warmup requests
    telemetry.jsonl          # 5 Hz samples: RSS, VMS, system memory, swap, pmset thermal, NVIDIA VRAM
    telemetry_summary.json   # peaks (process RSS and, on NVIDIA, device_memory)
    server.log               # llama-server stdout/stderr (also source of backend/offload evidence)
  experiment_summary.json    # run-level median/p95, aggregation source statistics, CV across runs
  gate_report.json           # assertion outcomes
  roofline_estimate.json     # idealized estimate where the experiment compares against the estimator
  interpretation.md          # written after reviewing the gate report
  chart.png                  # roofline / repeated-run chart for the reference bundle
```

## Call for reproduction

Have another Apple Silicon Mac or NVIDIA GPU? Open a **Hardware reproduction / methodology
question** issue using the template in
[`.github/ISSUE_TEMPLATE/hardware_reproduction.yml`](.github/ISSUE_TEMPLATE/hardware_reproduction.yml)
with your hardware details. Reproductions on new configurations are how untested rows in
`docs/hardware_matrix.md` become evidence; substantive methodological questions and critiques are
equally welcome. Do not attach model weights, API keys or private data.

## License

- **Repository code** (harness, tools, schemas, tests and configs): Apache License 2.0 — see
  [`LICENSE`](LICENSE).
- **Course content** (slides, text, diagrams, videos and written course materials in this
  repository): licensed under CC BY-NC-SA 4.0 unless a file states otherwise.
- **Model weights and tokenizer files** are not redistributed here; they remain under their own
  licences (the pinned primary model is Apache-2.0; see `model_lock.yaml` and `model_manifest.json`).

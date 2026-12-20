# NVIDIA GPU Reproduction Runbook

This runbook describes how to reproduce `h1n_rtx4090_qwen7b_q4_roofline` on an NVIDIA Linux GPU
host, using the pinned CUDA build of `llama.cpp` and the frozen primary model. The committed
reference bundle lives in `benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/` (5 runs, Gate 1
`pass`: 175.41 tokens/s median decode, 0.766× of the idealized estimate). It was produced on a
single rented on-demand RTX 4090 24 GB instance from a container image built from
`nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`; the image tag was recorded but the registry digest was
not captured because the historical bundle predates container digest capture. The exact OS, driver,
CUDA toolkit and hardware recorded at run time are in the bundle's `environment.json` and
`runs/*/run_manifest.json`.

The same steps apply to other NVIDIA GPUs, but the roofline bandwidth, TFLOPS figure and expected
decode rate must be recomputed for the target card (`docs/hardware_matrix.md`).

## What the harness provides for NVIDIA hosts

| Piece | Where |
|---|---|
| `llama.cpp` adapter with NVIDIA backend detection (CUDA init/offload lines recorded under `runtime_config.backend`) | `benchmarks/adapters/llama_cpp.py` |
| Linux/NVIDIA hardware capture (GPU name, VRAM total, driver, CUDA version) | `benchmarks/manifest.py` |
| Device-level VRAM sampler (`nvidia-smi`, 1 s cadence, separate from process RSS) | `benchmarks/telemetry.py`, `benchmarks/benchmark_runner.py` |
| `device_memory` manifest field (validated, separate from `peak_memory`) | `schemas/run_manifest.schema.json` |
| GGUF tensor profile for tensor-level roofline weight traffic (`gguf_tensor_profile.json`, tied to the manifest SHA-256) | `tools/derive_gguf_tensor_profile.py` |
| Container image provenance (`container` block in `environment.json`; resolved `sha256:` digest required before a container run) | `benchmarks/manifest.py`, `benchmarks/benchmark_runner.py` |
| Staging model files outside the checkout (`LLM_PERF_MODEL_DIR`, `LLM_PERF_MODEL_MANIFEST`) | `benchmarks/config.py`, `tools/fetch_model.py` |
| Pinned CUDA build script (commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`, `GGML_CUDA=ON`, `sm_89`) | `tools/setup_nvidia_pod.sh` |
| RTX 4090 experiment config (same workload/sampling as `m1max_qwen7b_q4_roofline`) | `benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml` |

The RTX 4090 config runs the same frozen Q4_K_M split GGUF, 512-token fixed prompts, 128 generated
tokens, `-c 2048`, greedy decoding (`temperature 0`, `top_p 1`, `seed 0`), 2 warmups, 5 measured
requests, 5 repetitions, `-ngl 99`, 6 threads, batch 2048 / ubatch 512 and `flash_attn auto` as
`m1max_qwen7b_q4_roofline`. Only `runtime.binary` differs: it points at the pinned CUDA build at
`/workspace/llama.cpp/build/bin/llama-server`, produced by `tools/setup_nvidia_pod.sh`.

## Host requirements

- An NVIDIA GPU supported by the pinned CUDA build. The committed RTX 4090 reference bundle used a
  24 GB RTX 4090 (compute capability 8.9).
- A Linux host with `nvcc`/CUDA devel toolkit (the reference run used CUDA 12.8.93 from an Ubuntu
  24.04 image), `git`, `cmake`, `build-essential`, `ninja-build` and Python 3.12.
- Roughly 20 GB of free disk for the CUDA toolkit, the build tree and the model files, plus enough
  host RAM for the build.
- SSH-only access is sufficient; no inbound services or open ports are required.
- If running inside a container, the immutable image reference and `sha256:` digest, resolved on
  the container host before launch (for example with `docker inspect`). The harness records them in
  `environment.json` and fails fast if a container is detected without a resolved digest.

## Pre-flight (on the local checkout)

```bash
python3 -m unittest discover -s tests -t .   # 69 tests, no GPU required
python3 tools/derive_gguf_tensor_profile.py --check
git status --short                           # clean tree before producing a bundle
```

If you are working from a local checkout, transfer it to the GPU host with `git clone` over SSH (or
copy a git bundle and clone from that). Record the commit used in every manifest
(`harness_git_sha`).

## Steps on the NVIDIA GPU host

1. **Confirm hardware and record the image, driver and CUDA lines**

   ```bash
   nvidia-smi
   nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
   head -n 2 /etc/os-release
   nvcc --version | tail -n 2
   ```

   **Container image digest (required for container runs).** The harness detects common container
   runtimes (`/.dockerenv`, `/run/.containerenv`, container environment markers, `/proc/1/cgroup`).
   A detected container must record a resolved immutable digest, otherwise the runner fails fast
   before writing any run output. Resolve the digest **on the container host** (outside the
   container) and export it in the shell that launches the runner:

   ```bash
   # On the container host — replace with your image reference/container name:
   docker inspect --format '{{index .RepoDigests 0}}' <image-or-container>
   # -> <repo>@sha256:<64 lowercase hex>
   # On some platforms use nerdctl inspect / crictl inspecti / podman inspect instead.

   # Inside the container (the shell that runs benchmark_runner.py):
   export LLM_PERF_CONTAINER_IMAGE='<repo>:<tag>@sha256:<64 lowercase hex>'
   # or split across two variables:
   export LLM_PERF_CONTAINER_IMAGE_REF='<repo>:<tag>'
   export LLM_PERF_CONTAINER_IMAGE_DIGEST='sha256:<64 lowercase hex>'
   ```

   The digest is recorded in `environment.json` under `container` (`detected`,
   `detection_sources`, `image_reference`, `image_digest`, `digest_required`, `digest_resolved`).
   The historical RTX 4090 reference bundle predates this field and has no recorded registry
   digest; do not infer or fabricate one for it.

2. **Clone the repository and install harness dependencies**

   Use the image's Python environment if it provides one (for example `/venv/main/bin/activate` on
   a CUDA devel image); otherwise create a virtual environment with `python3 -m venv .venv`. On a
   bare Ubuntu image, install the Python tooling first
   (`sudo apt-get install -y python3 python3-venv python3-pip`); `tools/setup_nvidia_pod.sh`
   installs missing `cmake`/`build-essential` when run as root.

   ```bash
   cd /workspace
   git clone <repository-url> local-llm-performance-engineering
   cd local-llm-performance-engineering
   . /venv/main/bin/activate        # or: python3 -m venv .venv && . .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

3. **Stage the frozen model outside the checkout and verify hashes**

   ```bash
   python3 tools/fetch_model.py --model-dir /workspace/models
   export LLM_PERF_MODEL_DIR=/workspace/models
   # Quick check that the override resolves:
   python3 -c "from benchmarks.config import load_experiment_config; print(load_experiment_config('benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml')['model'])"
   ```

   Then run the unit tests (the tokenizer test reads `$LLM_PERF_MODEL_DIR/tokenizer`):

   ```bash
   python3 -m unittest discover -s tests -t .   # must be all green on the host
   ```

4. **Build the pinned CUDA `llama-server`**

   ```bash
   bash tools/setup_nvidia_pod.sh
   # produces /workspace/llama.cpp/build/bin/llama-server, prints version + sha256
   ```

   Confirm the script reports `llama.cpp commit: 1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e` and
   that `llama-server --version` reports `version: 9000 (1a03cf47f)`.

5. **Quick adapter sanity check (not a recorded result)**

   ```bash
   export PATH=/workspace/llama.cpp/build/bin:$PATH   # h0_smoke resolves `llama-server` from PATH
   python3 benchmarks/benchmark_runner.py --config benchmarks/configs/h0_smoke.yaml --overwrite
   ```

   Confirm the run log shows `vram_peak=... GB (device)` and `gate_report.json` is `pass`.

6. **Run the RTX 4090 reference experiment**

   ```bash
   python3 benchmarks/benchmark_runner.py --config benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml
   ```

   The container digest environment variables from step 1 must be set in the shell that runs the
   runner. Expected artifacts under `benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/`: resolved config,
   `environment.json`, `runs.jsonl`, five run directories with `run_manifest.json`, `requests.jsonl`,
   `warmup_requests.jsonl`, `telemetry.jsonl`, `telemetry_summary.json`, `server.log`,
   `experiment_summary.json` and `gate_report.json`.

7. **Write the roofline estimate (after the runner, which replaces the bundle directory)**

   ```bash
   python3 tools/roofline_estimator.py --memory-bandwidth-gbps 1008 --context-length 512 \
     --prompt-tokens 512 --peak-fp16-tflops 165 \
     --json-out benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/roofline_estimate.json
   ```

   Idealized batch-1 decode estimate: **229.1 tokens/s** (tensor-level weight traffic
   4,370,560,992 B/token + KV 29,360,128 B at 512 ctx = 4,399,921,120 B/token at 1008 GB/s). The
   estimator validates `gguf_tensor_profile.json` against `model_manifest.json` automatically;
   `python3 tools/derive_gguf_tensor_profile.py --check` validates it standalone.
   Generate the chart with `python3 tools/plot_roofline.py h1n_rtx4090_qwen7b_q4_roofline` and
   write `interpretation.md` in the bundle.

8. **Copy the bundle back before destroying anything**

   Copy the entire `benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/` directory back to your
   local machine (for example with `scp -r`). Verify that the copy contains all five run
   directories, `environment.json`, `experiment_summary.json` and `gate_report.json` before
   proceeding. Everything on a rented instance is lost when it is destroyed.

9. **Inspect and explain the gate before recording** (can be done locally from the copied bundle)

   - Check `gate_report.json`. If the measured / idealized estimate ratio or CV assertion returns `warn`, write a
     non-empty `explanation` in the assertion block of the config, add `interpretation.md` and a
     chart, then re-run `python3 benchmarks/gate.py benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline`.
   - `fail` blocks recording; do not record around a fail.
   - Confirm `hardware.platform == "nvidia"`, `hardware.gpu_name`, `driver_version`,
     `cuda_version`, `runtime_config.backend.backend == "cuda"`, `offloaded_layers`/`total_layers`,
     `device_memory.scope == "device"`, `device_memory.memory_type == "vram"`, and
     `peak_memory.scope == "process"` are all present.
   - Confirm `environment.json` has a `container` block with `digest_resolved: true` and the
     resolved `image_digest` for container runs (`digest_required: false` on bare metal). The
     historical RTX 4090 bundle predates this field.
   - Confirm outputs are byte-identical within each prompt (`deterministic_outputs_identical: true`).
   - Commit the bundle and record the hardware, driver and runtime details in it.

10. **Tear down the GPU host**

    Stop or destroy the instance once the bundle is copied and verified. A stopped rented instance
    may continue to bill for storage.

## Comparability controls and known differences

| Control | M1 Max run (`m1max_qwen7b_q4_roofline`) | RTX 4090 run (`h1n_rtx4090_qwen7b_q4_roofline`) |
|---|---|---|
| Model + quant | `Qwen/Qwen2.5-7B-Instruct-GGUF` @ `bb5d59e0…` split Q4_K_M, 4,683,073,632 B | Same pinned files (hash-verified on the host) |
| Tokenizer + chat template | Pinned tokenizer @ `a09a3545…`, template SHA-256 `cd8e9439…527f` | Same pinned files, rendered by the same harness |
| Prompts / generation | 512-token prompts (`short_512.jsonl`), 128 output tokens, `ignore_eos: true` | Same |
| Sampling | `temperature 0`, `top_p 1`, `top_k 40`, `seed 0`, greedy | Same |
| Context / batching | `-c 2048`, `-np 1`, `cache_prompt: false` | Same |
| Runtime | `llama.cpp` `version: 9000 (1a03cf47f)`, Metal, Homebrew 1.2.0 (historical bundle; `tools/setup_macos.sh` builds the same commit from source) | `llama.cpp` same commit, CUDA build (`-DGGML_CUDA=ON`), binary SHA-256 recorded separately |
| Threads | `-t 6 -tb 6`, batch 2048, ubatch 512, `-fa auto` | Same configured values; host CPU differs |
| Accelerator | Apple M1 Max GPU, Metal, unified memory | NVIDIA RTX 4090 24 GB, CUDA, discrete VRAM + host RAM |
| Memory metric | `peak_memory`: process RSS in unified memory (`scope: process`) | `peak_memory`: process RSS in host RAM (`scope: process`, `memory_type: host_ram_rss`); `device_memory`: device VRAM (`scope: device`, `memory_type: vram`) — never presented as equivalent |
| Container image provenance | Not applicable (bare-metal macOS) | Historical run: image tag recorded, registry digest not captured; future container runs record a resolved `sha256:` digest and fail fast without one |

macOS `pmset -g therm` samples are best-effort; many rented datacenter GPUs expose no thermal
telemetry to the instance. GPU power/thermal capture is not part of this bundle.

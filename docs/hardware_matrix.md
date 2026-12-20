# Hardware Matrix

**Last updated:** 2026-12-20

This matrix separates configurations that have been **tested with the committed harness** from
configurations that are planned or untested. Results measured on one configuration are never
implied for another. In particular, 32 GB M1 Max results do **not** establish support for 16 GB
Apple Silicon Macs.

## Tested configurations

| Configuration | Memory | Accelerator / backend | Runtime build | Status | Evidence |
|---|---|---|---|---|---|
| MacBook Pro 18,2 — Apple M1 Max, 32-core GPU, 10-core CPU | 32 GB unified | Metal (`backend: metal`, 29/29 layers offloaded) | `llama-server` from Homebrew `llama.cpp` 1.2.0, `version: 9000 (1a03cf47f)` (historical bundle; `tools/setup_macos.sh` builds the same commit from source) | **Tested** — core harness and reference bundle (Gate 1 pass) | `benchmarks/results/m1max_qwen7b_q4_roofline/` (`environment.json`, `runs/*/run_manifest.json`, `runs/*/server.log`) |
| NVIDIA GeForce RTX 4090 24 GB on a rented on-demand Linux instance (AMD Ryzen 9 5900XT 32 vCPU host, 64 GB RAM), Ubuntu 24.04.5, driver 595.99.02, `nvidia-smi` CUDA 13.2, `nvcc` 12.8.93 | 24 GB VRAM + 64 GB host RAM | CUDA (`GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=89`, `backend: cuda`, 29/29 layers offloaded) | `llama-server` built from `llama.cpp` commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e` by `tools/setup_nvidia_pod.sh`, `version: 9000 (1a03cf47f)`, binary SHA-256 `0e3c8283…92696e`; container image tag recorded, registry digest not captured | **Tested** — RTX 4090 reference bundle (Gate 1 pass, 5 runs, 3.55× M1 Max decode) | `benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/` (`environment.json`, `runs/*/run_manifest.json`, `runs/*/server.log`, `interpretation.md`) |

## Untested configurations (no support claim)

| Configuration | Status | Notes |
|---|---|---|
| Other Apple Silicon Macs (M1/M2/M3/M4 families, Pro/Max/Ultra) | Untested | Harness captures hardware, but results may differ by bandwidth, GPU cores and OS version |
| 16 GB unified-memory Macs | Untested, not implied | The frozen Q4_K_M GGUF is 4.68 GB, but runtime/context memory and the harness were validated only on 32 GB; do not present 16 GB as supported |
| Other NVIDIA GPUs (RTX 3090/4080/5090, A10/L4/A100/H100, etc.) | Untested | Build script accepts `CUDA_ARCH`; roofline reference must be recomputed from the card's bandwidth and measured fresh |
| AMD/Intel GPUs, CPU-only llama.cpp | Untested | Adapter has no accelerator-specific assumptions, but no reference bundle exists |
| Other RTX 4090 hosts/instances and other cloud providers | Untested | Host CPU, RAM, driver and network vary; the RTX 4090 bundle is evidence only for the configuration recorded in its `environment.json` and run manifests |
| MLX, Ollama, vLLM, TensorRT-LLM runtimes | Not implemented | Only the `llama_cpp` adapter is implemented in the current harness |

## What the harness records for every run

| Field | M1 Max | RTX 4090 |
|---|---|---|
| `hardware.platform` | `apple_silicon` (with chip, GPU cores, memory) | `nvidia` (`gpu_name`, VRAM total, `driver_version`, `cuda_version` = driver-reported CUDA version from `nvidia-smi`, not the compile toolkit) |
| `runtime_version` | `version: 9000 (1a03cf47f)` | Same pinned commit, CUDA build |
| `runtime_config.backend` | `metal`, device name(s), `offloaded_layers` / `total_layers` parsed from `server.log` | `cuda`, device name(s), compute capability, `offloaded_layers` / `total_layers` parsed from `server.log` |
| `peak_memory` | `scope: process`, `memory_type: unified_memory` (RSS via `psutil` at 5 Hz) | `scope: process`, `memory_type: host_ram_rss` (RSS via `psutil` at 5 Hz) |
| `device_memory` | Absent (not a discrete device) | `scope: device`, `memory_type: vram`, `source: nvidia-smi` query of `memory.used` at 1 Hz; peak across samples |
| `container` | Not applicable on bare-metal macOS (historical bundle predates the field) | Image reference and resolved `sha256:` image digest; a detected container without a resolved digest fails fast before any run output is written (historical RTX 4090 bundle predates the field; its image digest was not captured) |

Process RSS and device VRAM are separate measurements with different scopes and are never summed
or compared as equivalent.

## Model compatibility and artifact identity

All configurations use the same base model and tokenizer revision: `Qwen/Qwen2.5-7B-Instruct`
@ `a09a35458c702b33eeacc393d103063234e8bc28`. The official `Qwen/Qwen2.5-7B-Instruct-GGUF` Q4_K_M
split (`bb5d59e06d9551d752d08b292a50eb208b07ab1f`, 4,683,073,632 bytes) is the canonical
cross-hardware artifact; the tested M1 Max and RTX 4090 bundles use the identical hash-verified
files, with chat-template SHA-256
`cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`. See `docs/model_freeze.md`,
`model_lock.yaml` and `model_manifest.json`; the harness cross-checks the lock against the manifest
and verifies files on disk before every run. Roofline weight traffic is derived at tensor level from
these frozen files into the checked-in `gguf_tensor_profile.json` (validated against
`model_manifest.json` by `tools/derive_gguf_tensor_profile.py`).

Planned rows that use MLX 4-bit or AWQ INT4 use separately pinned, explicitly documented,
non-byte-identical artifacts (different quantization formats from the Q4_K_M GGUF) and are not pure
runtime comparisons. v0.1.0 implements only the `llama_cpp` adapter; Ollama, MLX and vLLM adapters
are planned, not implemented.

## Updating this matrix

Only add a row to **Tested configurations** when an experiment on that configuration has a
schema-valid reference bundle with `gate_report.json` status `pass` (or documented `warn`) and the
manifest records the hardware, driver/runtime and memory fields above. Pending rows stay under
"Untested" until then.

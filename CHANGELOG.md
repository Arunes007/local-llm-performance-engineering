# Changelog

## v0.1.0 — 2026-12-20

Initial public release of the companion repository for *Local LLM Inference Optimization &
Performance Engineering* (*NVIDIA & Apple Silicon: Benchmarking, Quantization, CUDA, Metal,
llama.cpp, MLX, Ollama, vLLM and Production Serving*). It contains the measurement harness,
frozen model lock and two gated reference result bundles. It does not contain lecture scripts
or videos.

### Added

- **Frozen primary model lock:** `model_lock.yaml`, `model_manifest.json` and
  `docs/model_freeze.md` for Qwen2.5-7B-Instruct Q4_K_M (official two-file split GGUF), tokenizer,
  chat template and SHA-256 verification.
- **Benchmark harness:** `benchmarks/benchmark_runner.py`, the `llama.cpp` adapter, metrics,
  manifest and environment capture, run-level summarizer, gate evaluator, schema validation and
  JSON schemas.
- **Reference bundles (Gate 1 `pass`, 3 pass / 0 warn / 0 fail):**
  - `benchmarks/results/m1max_qwen7b_q4_roofline/` — Apple M1 Max 32 GB, Metal, 5 runs, median
    decode 49.46 tokens/s, 0.544× of the idealized estimate, CV 0.33%.
  - `benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/` — NVIDIA GeForce RTX 4090 24 GB, CUDA
    build of the same `llama.cpp` commit `1a03cf47f`, 5 runs, median decode 175.41 tokens/s,
    0.766× of the idealized estimate, CV 0.026%.
- **Tools:** GGUF tensor-profile derivation/validation (`tools/derive_gguf_tensor_profile.py`),
  tensor-level roofline estimator, roofline chart generator, prompt-set generator, model fetcher,
  macOS Metal build script (`tools/setup_macos.sh`) and NVIDIA CUDA build script
  (`tools/setup_nvidia_pod.sh`).
- **Documentation:** hardware matrix (`docs/hardware_matrix.md`), NVIDIA GPU reproduction runbook
  (`docs/nvidia_reproduction_runbook.md`) and cross-hardware technical write-up
  (`docs/cross_hardware_post.md`).
- **Contribution intake:** `.github/ISSUE_TEMPLATE/hardware_reproduction.yml` for methodology
  questions and hardware reproduction reports.

### Verification

- `python3 -m unittest discover -s tests -t .` — 69 tests pass (no GPU required).
- `model_lock.yaml` SHA-256:
  `064664715f44a411e2f86fdc5a2a6c56bab387bee6414207fcf0bdc0b2efea1b`.
- M1 Max clean-checkout verification: Gate 1 `pass`, 49.33 tokens/s (−0.27% vs committed bundle),
  0.543× of the idealized estimate (documented in the M1 Max bundle `interpretation.md`).
- RTX 4090 run: 2026-12-19 UTC, ≈10.9 min run window.

### Notes

- **Methodology correction (provenance-preserving).** Roofline weight traffic is modeled at
  tensor level from the checked-in deterministic `gguf_tensor_profile.json` derived read-only from
  the frozen GGUF headers (one embedding row per token, `output.weight` included in full, GGUF
  metadata/alignment excluded). Ratios are consistently labelled measured decode ÷ idealized
  estimate; they are first-order comparisons, not bandwidth-utilization or memory-efficiency
  measurements. Frozen model artifacts, workload definitions, runtime commit, raw evidence and
  measured medians are unchanged.
- **Runtime and artifact identity.** The M1 Max reference bundle used the Homebrew `llama.cpp`
  1.2.0 build at commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`; `tools/setup_macos.sh` builds
  the same commit from source (source builds may differ in binary SHA-256, which each run records).
  The M1 Max and RTX 4090 bundles use the identical frozen Q4_K_M split GGUF, the canonical
  cross-hardware artifact; planned MLX 4-bit and AWQ INT4 rows use separately pinned,
  non-byte-identical artifacts and are not pure runtime comparisons. v0.1.0 implements only the
  `llama_cpp` adapter; Ollama, MLX and vLLM adapters are planned, not implemented.
- **Container image provenance.** The historical RTX 4090 bundle's `environment.json` predates the
  `container` field: its image tag was recorded but the registry digest was not captured. Future
  container runs record a resolved `sha256:` image digest and fail fast without one.
- The reference bundles were recorded during pre-release development. Their `environment.json`
  and `run_manifest.json` files retain the recorded harness commit SHAs from that development
  history; those commits predate this public release. Local absolute paths in the M1 Max bundle's
  `environment.json`, run manifests and `server.log` files were replaced with `<repo>` / `<python>`
  placeholders for publication; recorded metrics, timestamps and artifact hashes are unchanged.
- `model_lock.yaml` and `model_manifest.json` are frozen and retain their original comments
  referencing internal production documents that are not part of this repository.
- The `h1n_` prefix in the RTX 4090 bundle identifier is retained from the original experiment ID.

### Licence

Repository code is Apache-2.0 (`LICENSE`); course content is CC BY-NC-SA 4.0 unless a file states
otherwise. Model weights and tokenizer files are not redistributed.

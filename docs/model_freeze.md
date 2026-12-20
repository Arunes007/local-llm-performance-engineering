# Primary Model Freeze — 2026-12-19

**Decision (2026-12-19):** `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0), with the official Qwen `Q4_K_M` GGUF split as the default quantized artifact. Human-readable lock record: [`model_lock.yaml`](../model_lock.yaml). Machine-readable record: [`model_manifest.json`](../model_manifest.json).

The freeze predates the committed reference benchmark runs and is fixed for the cross-hardware comparisons in this release. Before every run the harness cross-checks `model_lock.yaml` against `model_manifest.json` and verifies files on disk; any mismatch aborts.

## Pinned artifacts

| Artifact | Source | Revision | Files |
|---|---|---|---|
| Base model + tokenizer + chat template | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `tokenizer.json`, `tokenizer_config.json`, `config.json`, `generation_config.json` |
| Default GGUF (llama.cpp, Ollama) | `Qwen/Qwen2.5-7B-Instruct-GGUF` | `bb5d59e06d9551d752d08b292a50eb208b07ab1f` | `qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` (3,993,201,344 B), `qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf` (689,872,288 B) — Q4_K_M |
| MLX 4-bit (planned runtime comparison) | `mlx-community/Qwen2.5-7B-Instruct-4bit` | `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` | `model.safetensors` (4,284,346,255 B) |
| AWQ INT4 (planned vLLM serving comparison) | `Qwen/Qwen2.5-7B-Instruct-AWQ` | `b25037543e9394b818fdfca67ab2a00ecc7dd641` | AWQ INT4 |

**Chat template hash:** `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` (2,507 chars, from `tokenizer_config.json` at the pinned revision).

**SHA-256 digests:** see `model_manifest.json`. The loader verifies file sizes and digests before a run; mismatches abort.

## Comparability notes

- llama.cpp and Ollama use the same official Q4_K_M GGUF source.
- MLX 4-bit and AWQ INT4 are **documented format/conversion differences**, not byte-identical weights. Any row that includes them is labelled with that difference and is not presented as a pure runtime effect.
- OpenAI-compatible serving (vLLM/AWQ) is the production-serving comparison, not a primary cross-hardware runtime row.

## Model facts (pinned revision)

- 28 layers, hidden size 3584, 28 attention heads, 4 KV heads, head dim 128, vocab 152,064, max context 32,768, RoPE theta 1,000,000, untied embeddings.
- KV cache per token at FP16: `2 (K+V) × 28 layers × 4 KV heads × 128 head_dim × 2 bytes = 57,344 bytes` (56 KiB/token); 4,096 tokens ≈ 224 MiB. KV-cache quantization reduces this in proportion to the cache element size.

## Repository acquisition (no weights committed)

Weights live under `models/` (gitignored) and are acquired with `huggingface_hub` at the pinned revisions:

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
for f in ["qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
          "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf"]:
    hf_hub_download("Qwen/Qwen2.5-7B-Instruct-GGUF", f, revision="bb5d59e06d9551d752d08b292a50eb208b07ab1f", local_dir="models")
PY
```

Environment variable `LLM_PERF_MODEL_DIR` (default `models/`) locates the GGUF files and tokenizer
directory; `LLM_PERF_MODEL_MANIFEST` (default `model_manifest.json`) locates the machine record and
`LLM_PERF_MODEL_LOCK` (default `model_lock.yaml`) locates the lock record. The scripted downloader
verifies every file against the manifest:

```bash
python3 tools/fetch_model.py --model-dir models
```

On a separate NVIDIA host, stage the artifacts outside the checkout instead:

```bash
python3 tools/fetch_model.py --model-dir /workspace/models
export LLM_PERF_MODEL_DIR=/workspace/models
```

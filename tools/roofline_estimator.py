#!/usr/bin/env python3
"""Idealized roofline estimator for a dense decoder-only LLM (decimal GB units).

This tool computes order-of-magnitude bounds used in Module 1. It is a model,
not a promise: real runtimes achieve a fraction of the theoretical peak.

Model (batch-1 decode, short context):
    bytes_read_per_step  = weight_bytes_per_token + kv_bytes_per_token * context_length
    decode_tokens_per_s  = bandwidth_B_per_s * effective_fraction / bytes_read_per_step

Weight traffic is derived at tensor level from the checked-in, deterministic
GGUF tensor profile (`gguf_tensor_profile.json`, generated read-only from the
frozen GGUF headers by `tools/derive_gguf_tensor_profile.py` and tied to the
model_manifest.json SHA-256). Every tensor is assumed read once per decoded
token, except:
  - `token_embd.weight` contributes one embedding row (2,016 B for the frozen
    Q4_K_M model) per decoded token;
  - `output.weight` (untied LM head) is read in full (447,068,160 B).
GGUF metadata and alignment padding (5,953,632 B for the two frozen files) are
not read per token. KV geometry comes from the manifest's model facts.

The resulting decode rate is an idealized first-order estimate. Ratios shown
elsewhere as "measured / roofline" compare measured decode against this
estimate; they are not a bandwidth-utilization or memory-efficiency measurement.

Prefill (compute bound approximation):
    flops_per_prompt     = 2 * params * prompt_tokens
    prefill_tokens_per_s = peak_flops / flops_per_token

Examples:
    # M1 Max 32 GB (400 GB/s theoretical unified memory bandwidth), 512 ctx
    python3 tools/roofline_estimator.py --memory-bandwidth-gbps 400 --context-length 512

    # Write JSON for an experiment reference bundle
    python3 tools/roofline_estimator.py --memory-bandwidth-gbps 400 --context-length 512 \
        --prompt-tokens 512 --json-out benchmarks/results/m1max_qwen7b_q4_roofline/roofline_estimate.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import derive_gguf_tensor_profile as profile_mod  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

KV_BYTES_PER_ELEMENT = 2  # FP16 KV cache (default llama.cpp setting)
DEFAULT_MODEL_PARAMS = 7.61e9


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_model_facts(
    manifest_path: Path, profile_path: Path | None = None
) -> dict[str, Any]:
    """Load manifest model facts and validated tensor-profile weight traffic."""
    manifest_path = Path(manifest_path)
    if profile_path is None:
        profile_path = manifest_path.resolve().parent / "gguf_tensor_profile.json"
    profile_path = Path(profile_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    with open(profile_path, "r", encoding="utf-8") as f:
        raw_profile = f.read()
    profile = json.loads(raw_profile)
    traffic = profile_mod.validate_profile(profile, manifest_path)
    primary = m["primary"]
    total = primary["default_gguf"].get("total_size_bytes")
    if not total:
        total = sum(int(e["size_bytes"]) for e in primary["default_gguf"]["files"])
    totals = profile["totals"]
    return {
        "model_id": primary["model_id"],
        "model_revision": primary["model_revision"],
        "quant": primary["default_gguf"]["quant"],
        "weight_bytes_per_token": int(traffic["weight_bytes_per_token"]),
        "gguf_file_bytes": int(total),
        "tensor_data_bytes": int(totals["tensor_data_bytes"]),
        "non_tensor_overhead_bytes": int(totals["non_tensor_overhead_bytes"]),
        "tensor_profile": {
            "path": _display_path(profile_path),
            "sha256": hashlib.sha256(raw_profile.encode("utf-8")).hexdigest(),
            "profile_format": profile["profile_format"],
            "schema_version": profile["schema_version"],
            "manifest_sha256": profile["manifest"]["sha256"],
            "tensor_count": int(totals["tensor_count"]),
            "tensor_type_counts": dict(totals["tensor_type_counts"]),
            "generated_by": profile["generated_by"],
            "embedding_tensor": traffic["embedding_tensor"],
            "embedding_type": traffic["embedding_type"],
            "embedding_full_tensor_bytes": int(traffic["embedding_full_tensor_bytes"]),
            "embedding_row_bytes": int(traffic["embedding_row_bytes"]),
            "output_tensor": traffic["output_tensor"],
            "output_type": traffic["output_type"],
            "output_full_tensor_bytes": int(traffic["output_full_tensor_bytes"]),
            "output_share_of_weight_traffic": float(
                traffic["output_share_of_weight_traffic"]
            ),
            "embedding_row_share_of_weight_traffic": float(
                traffic["embedding_row_share_of_weight_traffic"]
            ),
            "weight_traffic_method": traffic["method"],
        },
        "num_layers": int(primary["num_hidden_layers"]),
        "num_kv_heads": int(primary["num_key_value_heads"]),
        "head_dim": int(primary["head_dim"]),
        "hidden_size": int(primary["hidden_size"]),
        "num_attention_heads": int(primary["num_attention_heads"]),
        "vocab_size": int(primary["vocab_size"]),
        "context_length_max": int(primary["context_length_max"]),
        "params": DEFAULT_MODEL_PARAMS,
    }


def estimate(
    facts: dict[str, Any],
    *,
    memory_bandwidth_gbps: float,
    effective_bandwidth_fraction: float,
    context_length: int,
    prompt_tokens: int,
    peak_fp16_tflops: float | None,
    effective_compute_fraction: float,
) -> dict[str, Any]:
    if memory_bandwidth_gbps <= 0:
        raise ValueError("memory_bandwidth_gbps must be > 0")
    if not 0 < effective_bandwidth_fraction <= 1:
        raise ValueError("effective_bandwidth_fraction must be in (0, 1]")
    if context_length < 1 or prompt_tokens < 1:
        raise ValueError("context_length and prompt_tokens must be >= 1")

    kv_bytes_per_token = (
        2  # K and V
        * facts["num_layers"]
        * facts["num_kv_heads"]
        * facts["head_dim"]
        * KV_BYTES_PER_ELEMENT
    )
    weight_bytes = int(facts["weight_bytes_per_token"])
    kv_bytes_at_context = kv_bytes_per_token * context_length
    bw_bytes_s = memory_bandwidth_gbps * 1e9 * effective_bandwidth_fraction

    bytes_per_step = weight_bytes + kv_bytes_at_context
    decode_tps = bw_bytes_s / bytes_per_step
    tprof = facts["tensor_profile"]

    batch_scaling = []
    for batch in (1, 2, 4, 8):
        step_bytes = weight_bytes + batch * kv_bytes_at_context
        per_step_tps = bw_bytes_s / step_bytes
        batch_scaling.append(
            {
                "batch_size": batch,
                "throughput_tokens_per_sec": per_step_tps * batch,
                "per_stream_tokens_per_sec": per_step_tps,
                "kv_read_fraction_of_step": (batch * kv_bytes_at_context) / step_bytes,
            }
        )

    result: dict[str, Any] = {
        "model_id": facts["model_id"],
        "model_revision": facts["model_revision"],
        "quant": facts["quant"],
        "inputs": {
            "memory_bandwidth_gbps": memory_bandwidth_gbps,
            "effective_bandwidth_fraction": effective_bandwidth_fraction,
            "context_length": context_length,
            "prompt_tokens": prompt_tokens,
            "peak_fp16_tflops": peak_fp16_tflops,
            "effective_compute_fraction": effective_compute_fraction,
            "kv_bytes_per_element": KV_BYTES_PER_ELEMENT,
        },
        "model": {
            "weight_bytes_per_token": weight_bytes,
            "weight_gb_per_token": weight_bytes / 1e9,
            "weight_gib_per_token": weight_bytes / (1024**3),
            "gguf_file_bytes": int(facts["gguf_file_bytes"]),
            "tensor_data_bytes": int(facts["tensor_data_bytes"]),
            "non_tensor_overhead_bytes": int(facts["non_tensor_overhead_bytes"]),
            "params_used": facts["params"],
        },
        "tensor_profile": dict(tprof),
        "kv_cache": {
            "kv_bytes_per_token": kv_bytes_per_token,
            "bytes_per_token_checksum": "2 (K,V) * layers * kv_heads * head_dim * 2 bytes",
            "kv_bytes_at_context": kv_bytes_at_context,
            "kv_mib_at_context": kv_bytes_at_context / (1024**2),
        },
        "decode_batch1": {
            "weight_bytes_per_token": weight_bytes,
            "kv_bytes_at_context": kv_bytes_at_context,
            "bytes_read_per_token": int(bytes_per_step),
            "kv_share_of_bytes_read": kv_bytes_at_context / bytes_per_step,
            "output_projection_share_of_weight_traffic": float(
                tprof["output_share_of_weight_traffic"]
            ),
            "embedding_row_share_of_weight_traffic": float(
                tprof["embedding_row_share_of_weight_traffic"]
            ),
            "effective_bandwidth_bytes_per_s": bw_bytes_s,
            "theoretical_tokens_per_sec": decode_tps,
            "note": (
                "Idealized first-order batch-1 memory-bound estimate. Achievable rate is lower "
                "by runtime/kernel overheads; measured/estimate is not a bandwidth-utilization "
                "or memory-efficiency measurement. Weights are assumed resident in memory."
            ),
        },
        "batch_scaling_batch1_decode_roofline": batch_scaling,
        "memory": {
            "weight_traffic_bytes_per_token": weight_bytes,
            "kv_cache_bytes_at_context_batch1": kv_bytes_at_context,
            "weight_traffic_plus_kv_bytes_per_token": int(bytes_per_step),
            "gguf_file_bytes_on_disk": int(facts["gguf_file_bytes"]),
            "tensor_data_bytes": int(facts["tensor_data_bytes"]),
            "note": (
                "Traffic accounting excludes compute buffers, runtime overhead and OS memory; "
                "GGUF metadata/alignment bytes are not read per token."
            ),
        },
        "caveats": [
            "Assumes a dense model; mixture-of-experts models activate only part of the weights and need their own estimate.",
            (
                "Weight traffic is modeled at tensor level from the checked-in GGUF tensor profile: "
                "token_embd.weight contributes one embedding row per decoded token "
                f"({tprof['embedding_row_bytes']:,} B), output.weight is read in full "
                f"({tprof['output_full_tensor_bytes']:,} B), and all other tensors are read once; "
                "GGUF metadata/alignment bytes are excluded."
            ),
            (
                "The ratio of measured decode rate to this idealized estimate is a first-order "
                "comparison, not a bandwidth-utilization or memory-efficiency measurement; it "
                "includes runtime overheads and modeling approximations."
            ),
            "Ignores kernel launch overhead, sampling cost, attention compute, and memory-system inefficiencies; achievable decode is normally well below the theoretical peak.",
            "Batch > 1 reuses weights across sequences; aggregate throughput can exceed the single-stream roofline until compute or KV traffic dominates.",
            "Prefill estimate uses 2 * params * tokens FLOPs and ignores attention quadratic terms and memory traffic.",
        ],
    }

    if peak_fp16_tflops:
        flops_per_prompt = 2.0 * facts["params"] * prompt_tokens
        flops_s = peak_fp16_tflops * 1e12 * effective_compute_fraction
        prefill_s = flops_per_prompt / flops_s
        result["prefill"] = {
            "flops_per_prompt": flops_per_prompt,
            "flops_per_token": 2.0 * facts["params"],
            "peak_fp16_tflops": peak_fp16_tflops,
            "effective_compute_fraction": effective_compute_fraction,
            "ideal_prefill_seconds": prefill_s,
            "ideal_tokens_per_sec": prompt_tokens / prefill_s,
            "note": "Idealized compute-bound prefill estimate; ignores attention quadratic cost and memory time.",
        }
    return result


def format_text(r: dict[str, Any]) -> str:
    d = r["decode_batch1"]
    t = r["tensor_profile"]
    lines = [
        f"Model: {r['model_id']} ({r['quant']}), weight traffic "
        f"{r['model']['weight_gb_per_token']:.3f} GB/token "
        f"(tensor profile: {t['path']})",
        f"GGUF files: {r['model']['gguf_file_bytes']:,} B on disk; tensor data "
        f"{r['model']['tensor_data_bytes']:,} B; non-tensor overhead "
        f"{r['model']['non_tensor_overhead_bytes']:,} B (not read per token)",
        f"KV cache: {r['kv_cache']['kv_bytes_per_token']:,} B/token; "
        f"{r['kv_cache']['kv_mib_at_context']:.1f} MiB at {r['inputs']['context_length']} ctx",
        f"Bandwidth: {r['inputs']['memory_bandwidth_gbps']:g} GB/s x "
        f"{r['inputs']['effective_bandwidth_fraction']:g} effective fraction",
        f"Decode roofline (batch 1, {r['inputs']['context_length']} ctx): "
        f"{d['theoretical_tokens_per_sec']:.1f} tokens/s "
        f"(reads {d['bytes_read_per_token']:,} B/token; KV share {100 * d['kv_share_of_bytes_read']:.2f}%)",
    ]
    if "prefill" in r:
        p = r["prefill"]
        lines.append(
            f"Prefill roofline ({r['inputs']['prompt_tokens']} tokens, "
            f"{p['peak_fp16_tflops']:g} TFLOPS peak): {p['ideal_tokens_per_sec']:.0f} tokens/s, "
            f"{p['ideal_prefill_seconds'] * 1000:.0f} ms"
        )
    lines.append("Batch scaling (aggregate tokens/s): " + ", ".join(
        f"b{b['batch_size']}={b['throughput_tokens_per_sec']:.1f}"
        for b in r["batch_scaling_batch1_decode_roofline"]
    ))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Idealized roofline estimate for the frozen primary model")
    parser.add_argument("--model-manifest", default=str(REPO_ROOT / "model_manifest.json"))
    parser.add_argument(
        "--tensor-profile",
        default=None,
        help="GGUF tensor profile JSON (default: gguf_tensor_profile.json beside the manifest)",
    )
    parser.add_argument("--memory-bandwidth-gbps", type=float, default=400.0,
                        help="Theoretical memory bandwidth in decimal GB/s (M1 Max: 400)")
    parser.add_argument("--effective-bandwidth-fraction", type=float, default=1.0,
                        help="Fraction of peak bandwidth assumed achievable (default 1.0 = pure roofline)")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--peak-fp16-tflops", type=float, default=10.4,
                        help="Peak FP16 accelerator throughput in TFLOPS; 0 disables prefill estimate")
    parser.add_argument("--effective-compute-fraction", type=float, default=1.0)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    facts = load_model_facts(
        Path(args.model_manifest),
        Path(args.tensor_profile) if args.tensor_profile else None,
    )
    result = estimate(
        facts,
        memory_bandwidth_gbps=args.memory_bandwidth_gbps,
        effective_bandwidth_fraction=args.effective_bandwidth_fraction,
        context_length=args.context_length,
        prompt_tokens=args.prompt_tokens,
        peak_fp16_tflops=args.peak_fp16_tflops if args.peak_fp16_tflops > 0 else None,
        effective_compute_fraction=args.effective_compute_fraction,
    )
    print(format_text(result))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

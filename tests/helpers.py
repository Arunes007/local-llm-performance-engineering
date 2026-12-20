"""Shared test fixtures for the H0a harness tests (stdlib unittest compatible)."""

from __future__ import annotations

from typing import Any

CHAT_TEMPLATE_SHA = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"


def make_hardware() -> dict[str, Any]:
    return {
        "platform": "apple_silicon",
        "chip": "Apple M1 Max",
        "gpu_name": "Apple M1 Max",
        "memory_bytes": 34359738368,
        "memory_type": "unified_memory",
        "os_version": "macOS 27.2.1",
        "driver_version": None,
        "cuda_version": None,
    }


def make_model_record(role: str = "primary", **overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "role": role,
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "tokenizer_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "quant": "Q4_K_M",
        "quant_method": "gguf",
        "conversion": "official Qwen GGUF release",
        "chat_template_sha": CHAT_TEMPLATE_SHA,
        "quant_source": {
            "repo": "Qwen/Qwen2.5-7B-Instruct-GGUF",
            "revision": "bb5d59e06d9551d752d08b292a50eb208b07ab1f",
            "files": [
                {
                    "name": "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
                    "size_bytes": 3993201344,
                    "sha256": "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db",
                },
                {
                    "name": "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
                    "size_bytes": 689872288,
                    "sha256": "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
                },
            ],
        },
    }
    record.update(overrides)
    return record


def make_run_manifest(
    run_id: str = "exp__run_01",
    experiment_id: str = "exp",
    repetition_index: int = 0,
    *,
    ttft_p50_ms: float = 100.0,
    ttft_p95_ms: float = 110.0,
    tpot_p50_ms: float | None = 20.0,
    tpot_p95_ms: float | None = 21.0,
    decode_tokens_per_sec: float | None = 50.0,
    throughput_tokens_per_sec: float | None = 48.0,
    **overrides: Any,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "repetition_index": repetition_index,
        "timestamp": "2026-12-19T00:00:00Z",
        "harness_git_sha": "0123456789abcdef0123456789abcdef01234567",
        "models": [make_model_record("primary")],
        "runtime": "llama.cpp",
        "runtime_version": "9000 (1a03cf47f)",
        "runtime_config": {"adapter": "llama_cpp"},
        "hardware": make_hardware(),
        "prompt_tokens": 512,
        "generation_tokens": 128,
        "context_length": 2048,
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 40, "seed": 0},
        "warmup_requests": 2,
        "requests_per_run": 5,
        "state": "steady-state",
        "deterministic": True,
        "seed": 0,
        "concurrency": 1,
        "load": {"pattern": "sequential", "open_loop_rate_per_s": None},
        "measurement_window": {"start_ns": 0, "end_ns": 1_000_000_000, "duration_s": 1.0},
        "timing_granularity": "client_token",
        "token_counting": "runtime_usage",
        "ttft_p50_ms": ttft_p50_ms,
        "ttft_p95_ms": ttft_p95_ms,
        "tpot_p50_ms": tpot_p50_ms,
        "tpot_p95_ms": tpot_p95_ms,
        "decode_tokens_per_sec": decode_tokens_per_sec,
        "throughput_tokens_per_sec": throughput_tokens_per_sec,
        "peak_memory": {
            "value_bytes": 5_100_000_000,
            "memory_type": "unified_memory",
            "source": "psutil RSS sampler",
            "scope": "process",
        },
        "cv": {
            "ttft": {"value": 0.02, "population": "requests"},
            "tpot": {"value": 0.01, "population": "requests"},
            "decode_tokens_per_sec": {"value": 0.01, "population": "requests"},
        },
        "p95_basis": "requests",
    }
    manifest.update(overrides)
    return manifest

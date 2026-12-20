"""Experiment configuration loading and validation.

Global defaults live in ``benchmarks/benchmark_config.yaml``; an experiment
file under ``benchmarks/configs/`` overrides them (deep merge for mappings,
replacement for lists). Assertions are declared in the experiment config and
evaluated by benchmarks/gate.py.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(ValueError):
    """Raised for an invalid experiment configuration."""


def deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        out = copy.deepcopy(base)
        for k, v in override.items():
            if k in out and isinstance(out[k], dict) and isinstance(v, dict):
                out[k] = deep_merge(out[k], v)
            else:
                out[k] = copy.deepcopy(v)
        return out
    return copy.deepcopy(override)


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{p}: top-level YAML must be a mapping")
    return data


def resolve_path(path: str | Path, repo_root: str | Path = REPO_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(repo_root) / p


def load_experiment_config(
    config_path: str | Path,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Load base + experiment YAML, merge, apply defaults and validate."""
    repo_root = Path(repo_root)
    base_path = repo_root / "benchmarks" / "benchmark_config.yaml"
    base = load_yaml(base_path) if base_path.is_file() else {}
    exp = load_yaml(config_path)
    cfg = deep_merge(base, exp)
    # Documented environment overrides (docs/model_freeze.md) let a rented or
    # remote host stage the frozen weights outside the repository checkout.
    model_block = cfg.get("model")
    if isinstance(model_block, dict):
        env_dir = os.environ.get("LLM_PERF_MODEL_DIR")
        if env_dir:
            model_block["dir"] = env_dir
        env_manifest = os.environ.get("LLM_PERF_MODEL_MANIFEST")
        if env_manifest:
            model_block["manifest"] = env_manifest
        env_lock = os.environ.get("LLM_PERF_MODEL_LOCK")
        if env_lock:
            model_block["lock"] = env_lock
    validate_config(cfg, repo_root=repo_root)
    return cfg


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def validate_config(cfg: dict[str, Any], repo_root: str | Path = REPO_ROOT) -> None:
    repo_root = Path(repo_root)
    exp_id = cfg.get("experiment_id")
    _require(
        isinstance(exp_id, str) and bool(exp_id) and exp_id.replace("_", "").isalnum() and exp_id.lower() == exp_id,
        "experiment_id must be a lowercase snake_case identifier",
    )
    adapter = cfg.get("adapter")
    _require(adapter in {"llama_cpp"}, f"unsupported adapter: {adapter!r}")
    _require(isinstance(cfg.get("repetitions"), int) and cfg["repetitions"] >= 1, "repetitions must be an integer >= 1")
    _require(isinstance(cfg.get("output_root"), str) and cfg["output_root"], "output_root must be a non-empty path")

    model = cfg.get("model") or {}
    _require(isinstance(model, dict), "model block must be a mapping")
    _require(isinstance(model.get("manifest", "model_manifest.json"), str), "model.manifest must be a path")
    _require(isinstance(model.get("lock", "model_lock.yaml"), str), "model.lock must be a path")
    _require(isinstance(model.get("dir", "models"), str), "model.dir must be a path")
    _require(model.get("artifact", "default_gguf") == "default_gguf", "only the frozen default_gguf artifact is supported in H0a")

    workload = cfg.get("workload")
    _require(isinstance(workload, dict), "workload block is required")
    prompt_set = workload.get("prompt_set")
    _require(isinstance(prompt_set, str) and bool(prompt_set), "workload.prompt_set is required")
    prompt_set_path = resolve_path(prompt_set, repo_root)
    _require(prompt_set_path.is_file(), f"prompt set not found: {prompt_set_path}")
    prompt_tokens = workload.get("prompt_tokens")
    _require(isinstance(prompt_tokens, int) and prompt_tokens >= 1, "workload.prompt_tokens must be an integer >= 1")
    gen = workload.get("generation_tokens")
    _require(isinstance(gen, int) and gen >= 2, "workload.generation_tokens must be an integer >= 2 (TPOT needs two tokens)")
    ctx = workload.get("context_length")
    _require(isinstance(ctx, int) and ctx >= 1, "workload.context_length must be an integer >= 1")
    _require(ctx > prompt_tokens + gen, "workload.context_length must exceed prompt_tokens + generation_tokens")
    _require(isinstance(workload.get("warmup_requests"), int) and workload["warmup_requests"] >= 0, "warmup_requests must be >= 0")
    _require(isinstance(workload.get("requests_per_run"), int) and workload["requests_per_run"] >= 1, "requests_per_run must be >= 1")
    _require(workload.get("state") in {"steady-state", "cold-start"}, "workload.state must be steady-state or cold-start")
    _require(isinstance(workload.get("deterministic"), bool), "workload.deterministic must be boolean")
    _require(isinstance(workload.get("concurrency", 1), int) and workload.get("concurrency", 1) >= 1, "workload.concurrency must be >= 1")

    sampling = workload.get("sampling")
    _require(isinstance(sampling, dict), "workload.sampling is required")
    _require(isinstance(sampling.get("temperature"), (int, float)) and sampling["temperature"] >= 0, "sampling.temperature must be >= 0")
    _require(isinstance(sampling.get("top_p"), (int, float)) and 0 <= sampling["top_p"] <= 1, "sampling.top_p must be in [0,1]")
    _require(isinstance(sampling.get("seed"), int), "sampling.seed must be an integer")
    if "top_k" in sampling:
        _require(isinstance(sampling["top_k"], int) and sampling["top_k"] >= 0, "sampling.top_k must be an integer >= 0")

    runtime = cfg.get("runtime")
    _require(isinstance(runtime, dict), "runtime block is required")
    _require(isinstance(runtime.get("name"), str) and runtime["name"], "runtime.name is required")
    _require(isinstance(runtime.get("binary"), str) and runtime["binary"], "runtime.binary is required")
    _require(isinstance(runtime.get("config", {}), dict), "runtime.config must be a mapping")

    assertions = cfg.get("assertions")
    _require(isinstance(assertions, list) and len(assertions) >= 1, "assertions must be a non-empty list")
    for a in assertions:
        _require(isinstance(a, dict), "each assertion must be a mapping")
        _require(bool(a), "empty assertion is not allowed")
    predictions = cfg.get("predictions", {})
    _require(isinstance(predictions, dict), "predictions must be a mapping")

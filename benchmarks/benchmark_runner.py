#!/usr/bin/env python3
"""H0a benchmark runner: run an experiment config, write manifests, summary, gate.

Usage:
    python benchmarks/benchmark_runner.py --config benchmarks/configs/<experiment_id>.yaml [--overwrite]

For every repetition the runner:
  1. verifies model_lock.yaml against model_manifest.json and verifies the
     frozen model + tokenizer artifacts against model_manifest.json,
  2. launches llama-server via LlamaCppAdapter and samples telemetry,
  3. sends unmeasured warmup requests, then the measured workload
     (sequential for concurrency=1, threaded for concurrency>1),
  4. writes runs/<run_id>/{run_manifest.json,requests.jsonl,warmup_requests.jsonl,
     telemetry.jsonl,telemetry_summary.json,server.log} and appends runs.jsonl.

After all repetitions it writes experiment_summary.json and evaluates the
Gate 1 assertions from the experiment config into gate_report.json.
Exit codes: 0 success (gate pass/warn), 2 gate fail, 1 execution error.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from benchmarks import config as config_mod
from benchmarks import gate as gate_mod
from benchmarks import manifest as manifest_mod
from benchmarks import metrics, prompts, schema_validation
from benchmarks.adapters.base import AdapterError, RequestResult, RequestSpec
from benchmarks.adapters.llama_cpp import LlamaCppAdapter
from benchmarks.summarize_runs import summarize_experiment
from benchmarks.telemetry import TelemetrySampler

REPO_ROOT = Path(__file__).resolve().parent.parent


def _pkg_version(name: str) -> str | None:
    try:
        import importlib.metadata as md

        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


def _runtime_version_probe(binary: str) -> dict[str, Any]:
    info: dict[str, Any] = {"binary": binary}
    resolved = shutil.which(binary) or binary
    try:
        resolved_path = str(Path(resolved).resolve())
        info["resolved_path"] = resolved_path
        info["binary_sha256"] = manifest_mod.sha256_file(resolved_path)
    except OSError:
        info["resolved_path"] = None
        info["binary_sha256"] = None
    try:
        proc = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, timeout=120, check=False
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        info["version_output_tail"] = "\n".join(out.strip().splitlines()[-6:])
        for line in out.splitlines():
            if line.strip().lower().startswith("version:"):
                info["version"] = line.split(":", 1)[1].strip()
                break
    except (OSError, subprocess.SubprocessError) as exc:
        info["probe_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _display_path(path: str | os.PathLike[str]) -> str:
    """Repository-relative path when inside the checkout, else absolute path."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _write_environment_record(
    exp_dir: Path,
    *,
    cfg_path: Path,
    cfg: dict[str, Any],
    freeze: dict[str, Any],
    git_state: dict[str, Any],
    hardware: dict[str, Any],
    container: dict[str, Any],
    verification: dict[str, Any],
    lock: dict[str, Any],
    lock_path: Path,
    tokenizer_dir: Path,
    command: list[str],
) -> None:
    binary = cfg["runtime"]["binary"]
    record = {
        "generated_at": manifest_mod.utc_now_iso(),
        "experiment_id": cfg["experiment_id"],
        "config_source": str(cfg_path),
        "command": command,
        "harness_git_sha": git_state["sha"],
        "harness_git_dirty": git_state["dirty"],
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hardware": hardware,
        "container": container,
        "model_manifest": _display_path(config_mod.resolve_path(cfg["model"]["manifest"], REPO_ROOT)),
        "model_lock": {
            "path": _display_path(lock_path),
            "sha256": manifest_mod.sha256_file(lock_path),
            "frozen_at": lock.get("frozen_at"),
            "status": lock.get("status"),
            "machine_record": lock.get("machine_record"),
        },
        "model_verification": {
            "hashes_checked": verification["hashes_checked"],
            "model_path": _display_path(verification["model_path"]),
            "gguf_paths": [_display_path(p) for p in verification["gguf_paths"]],
            "tokenizer_dir": _display_path(tokenizer_dir),
            "frozen_at": freeze.get("frozen_at"),
            "lock_matches_manifest": True,
        },
        "runtime": {
            "name": cfg["runtime"]["name"],
            "adapter": cfg["adapter"],
            "probe": _runtime_version_probe(binary),
        },
        "libraries": {
            "transformers": _pkg_version("transformers"),
            "tokenizers": _pkg_version("tokenizers"),
            "psutil": _pkg_version("psutil"),
            "PyYAML": _pkg_version("PyYAML"),
            "jsonschema": _pkg_version("jsonschema"),
            "huggingface_hub": _pkg_version("huggingface_hub"),
        },
    }
    manifest_mod.write_json(exp_dir / "environment.json", record)


def _load_tokenizer(tokenizer_dir: Path) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    return tok


def _result_row(
    run_id: str,
    request_index: int,
    spec: RequestSpec,
    result: RequestResult,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": run_id,
        "request_index": request_index,
        "request_id": spec.request_id,
        "prompt_id": spec.prompt_id,
        "prompt_tokens": spec.expected_prompt_tokens,
        "max_tokens": spec.max_tokens,
        "ok": bool(result.ok),
        "error": result.error,
        "http_status": result.http_status,
        "send_ns": result.send_ns,
        "connected_ns": result.connected_ns,
        "first_token_ns": result.first_token_ns,
        "last_token_ns": result.last_token_ns,
        "finish_ns": result.finish_ns,
        "connection_setup_ms": result.connection_setup_ms,
        "ttft_ms": None,
        "tpot_ms": None,
        "decode_tokens_per_sec": None,
        "output_tokens": result.output_tokens,
        "runtime_prompt_tokens": result.runtime_prompt_tokens,
        "content_chunks": result.content_chunks,
        "chunk_token_counts": result.chunk_token_counts,
        "timing_granularity": result.timing_granularity,
        "token_counting": result.token_counting,
        "finish_reason": result.finish_reason,
        "output_sha256": result.output_sha256,
        "output_text": result.output_text,
        "server_timings": result.server_timings,
    }
    if (
        result.ok
        and result.send_ns is not None
        and result.first_token_ns is not None
        and result.last_token_ns is not None
        and result.output_tokens is not None
    ):
        ttft = metrics.ttft_ms(result.send_ns, result.first_token_ns)
        tpot = metrics.tpot_ms(
            result.first_token_ns,
            result.last_token_ns,
            int(result.output_tokens),
            int(result.content_chunks),
        )
        row["ttft_ms"] = ttft
        row["tpot_ms"] = tpot
        row["decode_tokens_per_sec"] = metrics.per_request_tokens_per_sec(tpot)
    return row


def _run_one(
    *,
    adapter: LlamaCppAdapter,
    run_id: str,
    index: int,
    prompt_item: prompts.PromptItem,
    workload: dict[str, Any],
    sampling: dict[str, Any],
    measured: bool,
) -> tuple[RequestResult, RequestSpec]:
    tag = "req" if measured else "warmup"
    spec = RequestSpec(
        request_id=f"{run_id}__{tag}_{index:03d}",
        prompt_id=prompt_item.prompt_id,
        prompt=prompt_item.formatted_prompt,
        expected_prompt_tokens=prompt_item.token_count,
        max_tokens=int(workload["generation_tokens"]),
        sampling=sampling,
    )
    return adapter.generate(spec), spec


def _failure_detail(rows: list[dict[str, Any]]) -> str:
    bad = [r for r in rows if not r.get("ok")]
    return "; ".join(
        f"{r['request_id']}: {r.get('error')} (http={r.get('http_status')})" for r in bad[:3]
    )


def _execute_run(
    *,
    cfg: dict[str, Any],
    run_id: str,
    repetition_index: int,
    exp_dir: Path,
    primary_model: dict[str, Any],
    prompt_items: list[prompts.PromptItem],
    tokenizer: Any,
    hardware: dict[str, Any],
    git_state: dict[str, Any],
) -> dict[str, Any]:
    workload = cfg["workload"]
    sampling = dict(workload["sampling"])
    sampling.setdefault("top_k", 40)
    sampling.setdefault("min_p", 0.0)
    sampling.setdefault("repeat_penalty", 1.0)
    sampling.setdefault("presence_penalty", 0.0)
    sampling.setdefault("frequency_penalty", 0.0)
    run_dir = exp_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    adapter = LlamaCppAdapter(
        REPO_ROOT,
        cfg["runtime"],
        log_path=run_dir / "server.log",
        tokenizer=tokenizer,
    )
    telemetry_cfg = cfg.get("telemetry", {})
    sampler = TelemetrySampler(
        lambda: adapter.server_pid,
        run_dir / "telemetry.jsonl",
        interval_s=float(telemetry_cfg.get("sample_interval_s", 0.2)),
        thermal=str(telemetry_cfg.get("thermal", "auto")),
        thermal_interval_s=float(telemetry_cfg.get("thermal_interval_s", 2.0)),
        device_memory=telemetry_cfg.get("device_memory", "auto"),
        device_memory_interval_s=float(telemetry_cfg.get("device_memory_interval_s", 1.0)),
    )

    measured_rows: list[dict[str, Any]] = []
    warmup_rows: list[dict[str, Any]] = []
    runtime_version = ""
    runtime_config: dict[str, Any] = {}
    telemetry_summary: dict[str, Any] = {}
    started_at = manifest_mod.utc_now_iso()
    sampler_error: str | None = None

    try:
        sampler.start()
        try:
            adapter.start(
                [str(Path(p)) for p in cfg["_model_paths"]],
                int(workload["context_length"]),
                int(sampling["seed"]),
            )
            runtime_version = adapter.runtime_version()
            # Cross-check pinned-tokenizer prompt counts against runtime /tokenize.
            for item in prompt_items:
                adapter.check_prompt_tokens(item.prompt_id, item.formatted_prompt, item.token_count)
            runtime_config = adapter.runtime_config()

            # Unmeasured warmup requests.
            for w in range(int(workload["warmup_requests"])):
                item = prompt_items[w % len(prompt_items)]
                res, spec = _run_one(
                    adapter=adapter,
                    run_id=run_id,
                    index=w,
                    prompt_item=item,
                    workload=workload,
                    sampling=sampling,
                    measured=False,
                )
                row = _result_row(run_id, w, spec, res)
                warmup_rows.append(row)
                if not res.ok:
                    raise RuntimeError(f"warmup request failed: {res.error}")

            # Measured requests (sequential or concurrent clients).
            n = int(workload["requests_per_run"])
            concurrency = int(workload.get("concurrency", 1))
            if concurrency <= 1:
                pairs = [
                    _run_one(
                        adapter=adapter,
                        run_id=run_id,
                        index=i,
                        prompt_item=prompt_items[i % len(prompt_items)],
                        workload=workload,
                        sampling=sampling,
                        measured=True,
                    )
                    for i in range(n)
                ]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                    futures = [
                        ex.submit(
                            _run_one,
                            adapter=adapter,
                            run_id=run_id,
                            index=i,
                            prompt_item=prompt_items[i % len(prompt_items)],
                            workload=workload,
                            sampling=sampling,
                            measured=True,
                        )
                        for i in range(n)
                    ]
                    pairs = [f.result() for f in futures]
            for i, (res, spec) in enumerate(pairs):
                measured_rows.append(_result_row(run_id, i, spec, res))
        finally:
            # Snapshot runtime metadata before stopping the server.
            if runtime_config == {} and adapter.server_pid is not None:
                runtime_config = adapter.runtime_config()
            adapter.stop()
    finally:
        telemetry_summary = sampler.stop()
        sampler_error = telemetry_summary.get("error")
        manifest_mod.write_json(run_dir / "telemetry_summary.json", telemetry_summary)

    with open(run_dir / "warmup_requests.jsonl", "w", encoding="utf-8") as f:
        for r in warmup_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(run_dir / "requests.jsonl", "w", encoding="utf-8") as f:
        for r in measured_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if sampler_error:
        raise RuntimeError(f"telemetry sampler error: {sampler_error}")
    failed = [r for r in measured_rows if not r["ok"]]
    if failed:
        raise RuntimeError(
            f"run {run_id}: {len(failed)} measured request(s) failed: {_failure_detail(measured_rows)}"
        )

    stats = metrics.summarize_request_log(measured_rows)
    if stats["timing_granularity"] == "client_chunk_approximation" and stats["tpot_p50_ms"] is None:
        # TPOT N/A is schema-valid; keep going so the manifest records the finding.
        pass

    peak_rss = int(telemetry_summary.get("peak_rss_bytes") or 0)
    peak_uss = telemetry_summary.get("peak_uss_bytes")
    samples = int(telemetry_summary.get("samples") or 0)
    if samples <= 0 or (peak_rss <= 0 and not peak_uss):
        raise RuntimeError(
            f"run {run_id}: telemetry captured no memory samples for llama-server "
            f"(pid={adapter.server_pid}, samples={samples})"
        )
    peak_memory = {
        "value_bytes": peak_rss if peak_rss > 0 else int(peak_uss),
        "memory_type": "unified_memory" if hardware.get("memory_type") == "unified_memory" else "host_ram_rss",
        "source": (
            "psutil Process.memory_info().rss sampled every "
            f"{float(cfg.get('telemetry', {}).get('sample_interval_s', 0.2)):g} s by benchmarks/telemetry.py; "
            "process RSS of llama-server (includes file-backed pages of the mmap'd GGUF); "
            "not a device-level or whole-system measurement"
        ),
        "scope": "process",
        "uss_bytes": peak_uss,
        "vms_bytes": telemetry_summary.get("peak_vms_bytes"),
        "system_used_peak_bytes": telemetry_summary.get("peak_system_used_bytes"),
        "swap_used_peak_bytes": telemetry_summary.get("peak_swap_used_bytes"),
        "samples": samples,
    }

    # NVIDIA hosts: device-level VRAM peak recorded separately (never merged
    # with process RSS; scope=process and scope=device are not equivalent).
    device_memory: dict[str, Any] | None = None
    dm_summary = telemetry_summary.get("device_memory")
    if isinstance(dm_summary, dict) and int(dm_summary.get("samples") or 0) > 0:
        device_memory = {
            "value_bytes": int(dm_summary.get("peak_used_bytes") or 0),
            "memory_type": "vram",
            "source": str(dm_summary.get("source") or "nvidia-smi"),
            "scope": "device",
            "samples": int(dm_summary["samples"]),
            "first_sample_bytes": dm_summary.get("first_sample_bytes"),
            "gpu_total_bytes": dm_summary.get("total_bytes"),
        }

    concurrency = int(workload.get("concurrency", 1))
    load_pattern = "sequential" if concurrency == 1 else "closed_loop"
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "experiment_id": cfg["experiment_id"],
        "repetition_index": repetition_index,
        "timestamp": manifest_mod.utc_now_iso(),
        "harness_git_sha": git_state["sha"],
        "harness_git_dirty": git_state["dirty"],
        "models": [primary_model],
        "runtime": cfg["runtime"]["name"],
        "runtime_version": runtime_version,
        "runtime_config": runtime_config,
        "hardware": hardware,
        "prompt_tokens": int(workload["prompt_tokens"]),
        "generation_tokens": int(workload["generation_tokens"]),
        "context_length": int(workload["context_length"]),
        "sampling": sampling,
        "warmup_requests": int(workload["warmup_requests"]),
        "requests_per_run": int(workload["requests_per_run"]),
        "state": str(workload["state"]),
        "deterministic": bool(workload["deterministic"]),
        "seed": int(sampling["seed"]),
        "concurrency": concurrency,
        "load": {"pattern": load_pattern, "open_loop_rate_per_s": None},
        "measurement_window": {
            "start_ns": int(stats["window_start_ns"]),
            "end_ns": int(stats["window_end_ns"]),
            "duration_s": float(stats["window_seconds"]),
        },
        "timing_granularity": stats["timing_granularity"],
        "token_counting": stats["token_counting"],
        "ttft_p50_ms": stats["ttft_p50_ms"],
        "ttft_p95_ms": stats["ttft_p95_ms"],
        "tpot_p50_ms": stats["tpot_p50_ms"],
        "tpot_p95_ms": stats["tpot_p95_ms"],
        "decode_tokens_per_sec": stats["decode_tokens_per_sec"],
        "throughput_tokens_per_sec": stats["throughput_tokens_per_sec"],
        "peak_memory": peak_memory,
        "cv": stats["cv"],
        "p95_basis": "requests",
        "notes": (
            f"started_at={started_at}; run_dir=runs/{run_id}; "
            f"output_tokens_total={stats['output_tokens_total']}; "
            f"window_seconds={stats['window_seconds']:.4f}; "
            f"content_chunks_per_request={measured_rows[0]['content_chunks']}"
        ),
    }
    if bool(workload["deterministic"]):
        # Outputs are comparable only across requests that use the same prompt.
        manifest["deterministic_outputs_identical"] = metrics.deterministic_outputs_identical(
            measured_rows
        )
    if device_memory is not None:
        manifest["device_memory"] = device_memory

    schema_validation.validate_run_manifest(manifest)
    manifest_mod.write_json(run_dir / "run_manifest.json", manifest)
    manifest_mod.append_jsonl(
        exp_dir / "runs.jsonl",
        {
            "run_id": run_id,
            "experiment_id": cfg["experiment_id"],
            "repetition_index": repetition_index,
            "run_dir": f"runs/{run_id}",
            "timestamp": manifest["timestamp"],
            "ttft_p50_ms": manifest["ttft_p50_ms"],
            "ttft_p95_ms": manifest["ttft_p95_ms"],
            "tpot_p50_ms": manifest["tpot_p50_ms"],
            "tpot_p95_ms": manifest["tpot_p95_ms"],
            "decode_tokens_per_sec": manifest["decode_tokens_per_sec"],
            "throughput_tokens_per_sec": manifest["throughput_tokens_per_sec"],
            "peak_memory_bytes": peak_memory["value_bytes"],
            "harness_git_sha": manifest["harness_git_sha"],
        },
    )
    return manifest


def run_experiment(
    cfg_path: str | Path,
    *,
    overwrite: bool = False,
    verify_hashes: bool = True,
    skip_gate: bool = False,
) -> int:
    cfg_path = Path(cfg_path)
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config not found: {cfg_path}")

    cfg = config_mod.load_experiment_config(cfg_path, repo_root=REPO_ROOT)
    container_image = manifest_mod.collect_container_image()
    exp_id = cfg["experiment_id"]
    output_root = config_mod.resolve_path(cfg["output_root"], REPO_ROOT)
    exp_dir = output_root / exp_id

    freeze_path = config_mod.resolve_path(cfg["model"]["manifest"], REPO_ROOT)
    freeze = manifest_mod.load_model_freeze(freeze_path)
    lock_path = config_mod.resolve_path(cfg["model"]["lock"], REPO_ROOT)
    lock = manifest_mod.load_model_lock(lock_path)
    manifest_mod.verify_model_lock(lock, freeze)
    model_dir = config_mod.resolve_path(cfg["model"]["dir"], REPO_ROOT)
    verification = manifest_mod.verify_model_artifacts(
        freeze, model_dir, verify_hashes=verify_hashes
    )
    primary_model = verification["primary_model"]
    cfg["_model_paths"] = verification["gguf_paths"]

    git_state = manifest_mod.git_state(REPO_ROOT)
    hardware = manifest_mod.collect_hardware()

    tokenizer_dir = Path(verification["tokenizer_dir"])
    tokenizer = _load_tokenizer(tokenizer_dir)
    prompt_set_path = config_mod.resolve_path(cfg["workload"]["prompt_set"], REPO_ROOT)
    prompt_items = prompts.load_prompt_set(
        prompt_set_path,
        tokenizer,
        expected_tokens=int(cfg["workload"]["prompt_tokens"]),
    )

    if exp_dir.exists() and (exp_dir / "runs").exists() and any((exp_dir / "runs").iterdir()):
        if not overwrite:
            raise RuntimeError(
                f"{exp_dir} already contains runs; pass --overwrite to replace them"
            )
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "runs").mkdir(exist_ok=True)

    # Store the resolved configuration snapshot (without internal keys).
    public_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(exp_dir / "experiment_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(public_cfg, f, sort_keys=False, allow_unicode=True)
    manifest_mod.write_json(exp_dir / "resolved_config.json", public_cfg)

    command = [sys.executable, str(Path(__file__).resolve())] + sys.argv[1:]
    _write_environment_record(
        exp_dir,
        cfg_path=cfg_path,
        cfg=cfg,
        freeze=freeze,
        git_state=git_state,
        hardware=hardware,
        container=container_image,
        verification=verification,
        lock=lock,
        lock_path=lock_path,
        tokenizer_dir=tokenizer_dir,
        command=command,
    )

    print(
        f"[{exp_id}] model lock ok (lock matches manifest; {verification['hashes_checked']} hashes checked); "
        f"prompts={len(prompt_items)}x{cfg['workload']['prompt_tokens']} tok; "
        f"reps={cfg['repetitions']} warmup={cfg['workload']['warmup_requests']} "
        f"requests={cfg['workload']['requests_per_run']} "
        f"gen={cfg['workload']['generation_tokens']} tok "
        f"concurrency={cfg['workload'].get('concurrency', 1)}; harness={git_state['sha'][:12]}"
        + (" (dirty)" if git_state["dirty"] else ""),
        flush=True,
    )

    for rep in range(int(cfg["repetitions"])):
        run_id = f"{exp_id}__run_{rep + 1:02d}"
        t0 = time.monotonic()
        print(f"[{exp_id}] run {rep + 1}/{cfg['repetitions']} ({run_id}) ...", flush=True)
        m = _execute_run(
            cfg=cfg,
            run_id=run_id,
            repetition_index=rep,
            exp_dir=exp_dir,
            primary_model=primary_model,
            prompt_items=prompt_items,
            tokenizer=tokenizer,
            hardware=hardware,
            git_state=git_state,
        )
        dt = time.monotonic() - t0
        vram_note = ""
        if isinstance(m.get("device_memory"), dict):
            vram_note = f" vram_peak={m['device_memory']['value_bytes'] / 1e9:.2f} GB (device)"
        decode_rate = m["decode_tokens_per_sec"]
        throughput = m["throughput_tokens_per_sec"]
        print(
            f"[{exp_id}] run {rep + 1} done in {dt:.1f}s: ttft_p50={m['ttft_p50_ms']:.2f} ms "
            f"tpot_p50={m['tpot_p50_ms']} ms "
            f"decode={None if decode_rate is None else round(decode_rate, 2)} tok/s "
            f"throughput={None if throughput is None else round(throughput, 2)} tok/s "
            f"granularity={m['timing_granularity']} "
            f"rss_peak={m['peak_memory']['value_bytes'] / 1e9:.2f} GB"
            f"{vram_note}",
            flush=True,
        )

    summary = summarize_experiment(exp_dir, write=True)
    rls = summary["run_level_statistics"]
    print(
        f"[{exp_id}] summary: repetitions={summary['repetitions']} "
        f"ttft_median={rls['ttft_median_ms']:.2f} ms ttft_p95={rls['ttft_p95_ms']:.2f} ms "
        f"tpot_median={rls['tpot_median_ms']} ms tpot_p95={rls['tpot_p95_ms']} ms "
        f"decode_median={rls['decode_tokens_per_sec_median']} tok/s "
        f"throughput_median={rls['throughput_tokens_per_sec_median']} tok/s "
        f"cv_tpot={summary['cv']['tpot']['value']}",
        flush=True,
    )

    if skip_gate:
        print(f"[{exp_id}] gate skipped (--skip-gate)", flush=True)
        return 0
    report = gate_mod.evaluate_experiment_dir(exp_dir, write=True)
    print(gate_mod.format_gate(report), flush=True)
    print(f"[{exp_id}] wrote {exp_dir / 'gate_report.json'}", flush=True)
    if report["status"] == "fail":
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an H0a benchmark experiment")
    parser.add_argument("--config", required=True, help="Path to an experiment YAML config")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing experiment results directory",
    )
    parser.add_argument(
        "--no-hash-verify",
        action="store_true",
        help="Skip SHA-256 verification of model/tokenizer files (size checks still apply; debugging only)",
    )
    parser.add_argument(
        "--skip-gate",
        action="store_true",
        help="Write manifests and summary but do not evaluate gate assertions",
    )
    args = parser.parse_args(argv)
    try:
        return run_experiment(
            args.config,
            overwrite=args.overwrite,
            verify_hashes=not args.no_hash_verify,
            skip_gate=args.skip_gate,
        )
    except (AdapterError, RuntimeError, config_mod.ConfigError, prompts.PromptError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

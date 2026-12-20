"""Gate 1 evaluator: turn declared assertions into gate_report.json.

Assertion types
---------------
field_present                 required fields exist in every run manifest
ratio_in_range                run-level median metric / reference in [low, high]
value_in_range                run-level metric in [low, high]
relative_difference_at_most   |a - b| / mean(a, b) <= max for the first two runs
cv_at_most                    run-level CV of a metric <= max

Each assertion returns pass, warn or fail. severity ("warn" or "fail") decides
the non-passing status; field_present always fails. Aggregate status is fail if
any assertion fails, warn if any warns, else pass. A warn needs a non-empty
explanation before release (D5/A4/L3): add ``explanation: ...`` to the
assertion (or update it after observing the measurement) and re-run:

    python benchmarks/gate.py <experiment_dir>

Usage:
    python benchmarks/gate.py <experiment_dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import manifest, metrics, schema_validation
from benchmarks.summarize_runs import load_run_manifests, summarize_experiment

ASSERTION_TYPES = (
    "field_present",
    "ratio_in_range",
    "value_in_range",
    "relative_difference_at_most",
    "cv_at_most",
)

SUMMARY_METRIC_ALIASES = {
    "decode_tokens_per_sec": "decode_tokens_per_sec_median",
    "throughput_tokens_per_sec": "throughput_tokens_per_sec_median",
    "ttft": "ttft_median_ms",
    "tpot": "tpot_median_ms",
}

RUN_METRIC_KEYS = {
    "decode_tokens_per_sec": "decode_tokens_per_sec",
    "ttft": "ttft_p50_ms",
    "tpot": "tpot_p50_ms",
}

SUMMARY_METRICS = {
    "decode_tokens_per_sec",
    "throughput_tokens_per_sec",
    "ttft",
    "tpot",
    "decode_tokens_per_sec_median",
    "throughput_tokens_per_sec_median",
    "ttft_median_ms",
    "ttft_p95_ms",
    "tpot_median_ms",
    "tpot_p95_ms",
}

CV_METRICS = {"ttft", "tpot", "decode_tokens_per_sec", "throughput_tokens_per_sec"}


def _num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def normalize_assertions(
    raw_assertions: list[dict[str, Any]],
    predictions: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Normalize explicit and compact assertion forms; validate parameters."""
    predictions = predictions or {}
    normalized: list[dict[str, Any]] = []
    for i, raw in enumerate(raw_assertions):
        if not isinstance(raw, dict) or not raw:
            raise ValueError(f"assertion #{i} must be a non-empty mapping")
        if "type" in raw:
            kind = raw["type"]
            params = {k: v for k, v in raw.items() if k != "type"}
        else:
            present = [k for k in ASSERTION_TYPES if k in raw]
            if len(present) != 1:
                raise ValueError(
                    f"assertion #{i}: either give 'type' or exactly one compact key from {ASSERTION_TYPES}"
                )
            kind = present[0]
            compact_value = raw[kind]
            params = {k: v for k, v in raw.items() if k != kind}
            if kind == "field_present":
                params["fields"] = compact_value
            elif kind in {"ratio_in_range", "value_in_range"}:
                if not isinstance(compact_value, (list, tuple)) or len(compact_value) != 2:
                    raise ValueError(f"assertion #{i}: {kind} compact form needs [low, high]")
                params.setdefault("low", compact_value[0])
                params.setdefault("high", compact_value[1])
            elif kind in {"relative_difference_at_most", "cv_at_most"}:
                params["max"] = compact_value
        if kind not in ASSERTION_TYPES:
            raise ValueError(f"assertion #{i}: unknown type {kind!r}")
        explanation = params.pop("explanation", None)
        if explanation is not None and (not isinstance(explanation, str) or not explanation.strip()):
            explanation = None
        severity = params.get("severity", "warn" if kind == "cv_at_most" else "fail")
        if kind != "field_present" and severity not in {"warn", "fail"}:
            raise ValueError(f"assertion #{i}: severity must be 'warn' or 'fail'")

        if kind == "field_present":
            fields = params.get("fields")
            if not isinstance(fields, list) or not fields or not all(isinstance(f, str) and f for f in fields):
                raise ValueError(f"assertion #{i}: field_present needs a non-empty list of field names")
            if "severity" in params:
                raise ValueError(f"assertion #{i}: field_present severity is always fail")
            config = {"fields": list(fields)}
        elif kind == "ratio_in_range":
            metric = params.get("metric", "decode_tokens_per_sec")
            if metric not in SUMMARY_METRICS:
                raise ValueError(
                    f"assertion #{i}: ratio_in_range metric must be one of {sorted(SUMMARY_METRICS)}"
                )
            reference = params.get("reference", predictions.get(metric))
            if reference is None:
                raise ValueError(
                    f"assertion #{i}: ratio_in_range needs a reference or predictions.{metric}"
                )
            reference = _num(reference, "reference")
            if reference <= 0:
                raise ValueError(f"assertion #{i}: reference must be > 0")
            low = _num(params.get("low"), "low")
            high = _num(params.get("high"), "high")
            if low > high:
                raise ValueError(f"assertion #{i}: low must be <= high")
            config = {
                "metric": str(metric),
                "reference": reference,
                "low": low,
                "high": high,
                "severity": severity,
            }
        elif kind == "value_in_range":
            metric = params.get("metric")
            if not isinstance(metric, str) or metric not in SUMMARY_METRICS:
                raise ValueError(
                    f"assertion #{i}: value_in_range metric must be one of {sorted(SUMMARY_METRICS)}"
                )
            low = _num(params.get("low"), "low")
            high = _num(params.get("high"), "high")
            if low > high:
                raise ValueError(f"assertion #{i}: low must be <= high")
            config = {"metric": metric, "low": low, "high": high, "severity": severity}
        elif kind == "relative_difference_at_most":
            metric = params.get("metric", "decode_tokens_per_sec")
            if metric not in RUN_METRIC_KEYS:
                raise ValueError(
                    f"assertion #{i}: relative_difference_at_most metric must be one of {sorted(RUN_METRIC_KEYS)}"
                )
            max_value = _num(params.get("max"), "max")
            if max_value < 0:
                raise ValueError(f"assertion #{i}: max must be >= 0")
            config = {"metric": str(metric), "max": max_value, "severity": severity}
        else:  # cv_at_most
            metric = params.get("metric", "tpot")
            if metric not in CV_METRICS:
                raise ValueError(
                    f"assertion #{i}: cv_at_most metric must be one of {sorted(CV_METRICS)}"
                )
            max_value = _num(params.get("max"), "max")
            if max_value < 0:
                raise ValueError(f"assertion #{i}: max must be >= 0")
            config = {"metric": str(metric), "max": max_value, "severity": severity}

        normalized.append({"type": kind, "config": config, "explanation": explanation or None})
    return normalized


def _get_path(obj: Any, path: str) -> tuple[bool, Any]:
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def _summary_metric(metric: str, summary: dict[str, Any]) -> float | None:
    stats = summary["run_level_statistics"]
    key = SUMMARY_METRIC_ALIASES.get(metric, metric)
    if key not in stats:
        raise ValueError(f"unknown summary metric {metric!r}")
    return stats[key]


def _eval_field_present(params: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    fields = params["fields"]
    missing: list[dict[str, str]] = []
    for run in runs:
        for field in fields:
            ok, value = _get_path(run, field)
            if not ok or value is None or (isinstance(value, str) and not value.strip()):
                missing.append({"run_id": str(run.get("run_id")), "field": field})
    passed = not missing
    return {
        "status": "pass" if passed else "fail",
        "observed": {"runs_checked": len(runs), "missing": missing},
        "expected": {"fields": fields},
        "message": (
            f"all {len(fields)} required field(s) present in {len(runs)} run manifest(s)"
            if passed
            else f"{len(missing)} missing required field(s): "
            + ", ".join(f"{m['run_id']}:{m['field']}" for m in missing[:6])
        ),
    }


def _eval_ratio_in_range(
    params: dict[str, Any], runs: list[dict[str, Any]], summary: dict[str, Any]
) -> dict[str, Any]:
    metric = params["metric"]
    reference = params["reference"]
    low, high, severity = params["low"], params["high"], params["severity"]
    value = _summary_metric(metric, summary)
    if value is None:
        return {
            "status": "fail",
            "observed": {"metric": metric, "value": None, "ratio": None},
            "expected": {"ratio_in_range": [low, high], "reference": reference},
            "message": f"{metric} is unavailable (N/A); cannot compute ratio against {reference}",
        }
    value = float(value)
    ratio = value / reference
    ok = low <= ratio <= high
    status = "pass" if ok else severity
    verdict = "within" if ok else ("outside range -> " + severity)
    return {
        "status": status,
        "observed": {"metric": metric, "value": value, "ratio": ratio},
        "expected": {"ratio_in_range": [low, high], "reference": reference},
        "message": (
            f"run-level median {metric}={value:.3f} is {ratio:.3f}x reference {reference:g} "
            f"(allowed {low:g}-{high:g}); {verdict}"
        ),
    }


def _eval_value_in_range(
    params: dict[str, Any], runs: list[dict[str, Any]], summary: dict[str, Any]
) -> dict[str, Any]:
    metric = params["metric"]
    low, high, severity = params["low"], params["high"], params["severity"]
    value = _summary_metric(metric, summary)
    if value is None:
        return {
            "status": "fail",
            "observed": {"metric": metric, "value": None},
            "expected": {"value_in_range": [low, high]},
            "message": f"{metric} is unavailable (N/A)",
        }
    value = float(value)
    ok = low <= value <= high
    status = "pass" if ok else severity
    return {
        "status": status,
        "observed": {"metric": metric, "value": value},
        "expected": {"value_in_range": [low, high]},
        "message": (
            f"run-level median {metric}={value:.3f} "
            f"{'within' if ok else 'outside'} [{low:g}, {high:g}]"
        ),
    }


def _eval_relative_difference(
    params: dict[str, Any], runs: list[dict[str, Any]], summary: dict[str, Any]
) -> dict[str, Any]:
    metric = params["metric"]
    max_value, severity = params["max"], params["severity"]
    key = RUN_METRIC_KEYS[metric]
    ordered = sorted(runs, key=lambda m: int(m["repetition_index"]))
    pairs = [(str(m["run_id"]), m.get(key)) for m in ordered if m.get(key) is not None]
    expected = {"relative_difference_at_most": max_value, "metric": metric}
    if len(pairs) < 2:
        return {
            "status": "fail",
            "observed": {"metric": metric, "available_runs": len(pairs), "relative_difference": None},
            "expected": expected,
            "message": f"need at least two runs with {metric} for a relative-difference check",
        }
    (id_a, a), (id_b, b) = pairs[0], pairs[1]
    rel = metrics.relative_difference(float(a), float(b))
    ok = rel is not None and rel <= max_value
    status = "pass" if ok else severity
    rel_s = "None" if rel is None else f"{rel:.4f}"
    return {
        "status": status,
        "observed": {
            "metric": metric,
            "run_ids": [id_a, id_b],
            "values": [float(a), float(b)],
            "relative_difference": rel,
        },
        "expected": expected,
        "message": (
            f"first two runs differ by {rel_s} relative on {metric} "
            f"(allowed <= {max_value:g}); " + ("within tolerance" if ok else "outside tolerance -> " + severity)
        ),
    }


def _eval_cv_at_most(
    params: dict[str, Any], runs: list[dict[str, Any]], summary: dict[str, Any]
) -> dict[str, Any]:
    metric = params["metric"]
    max_value, severity = params["max"], params["severity"]
    entry = (summary.get("cv") or {}).get(metric) or {}
    value = entry.get("value")
    expected = {"cv_at_most": max_value, "metric": metric, "population": "runs"}
    if value is None:
        return {
            "status": "fail",
            "observed": {"metric": metric, "cv": None},
            "expected": expected,
            "message": f"CV for {metric} is unavailable (metric N/A or fewer than two runs)",
        }
    value = float(value)
    ok = value <= max_value
    status = "pass" if ok else severity
    return {
        "status": status,
        "observed": {"metric": metric, "cv": value},
        "expected": expected,
        "message": (
            f"run-level CV of {metric} is {value:.4f} "
            f"({'<= ' if ok else '> '}{max_value:g} target); "
            + ("target met" if ok else "target missed (not pass/fail) -> " + severity)
        ),
    }


def evaluate_gate(
    config: dict[str, Any],
    runs: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all declared assertions and return a gate_report dict."""
    if not runs:
        raise ValueError("no runs supplied to gate evaluation")
    assertions = normalize_assertions(config.get("assertions") or [], config.get("predictions"))
    if not assertions:
        raise ValueError("experiment config declares no assertions")
    results: list[dict[str, Any]] = []
    for item in assertions:
        kind = item["type"]
        params = item["config"]
        if kind == "field_present":
            out = _eval_field_present(params, runs)
        elif kind == "ratio_in_range":
            out = _eval_ratio_in_range(params, runs, summary)
        elif kind == "value_in_range":
            out = _eval_value_in_range(params, runs, summary)
        elif kind == "relative_difference_at_most":
            out = _eval_relative_difference(params, runs, summary)
        elif kind == "cv_at_most":
            out = _eval_cv_at_most(params, runs, summary)
        else:  # pragma: no cover - normalize_assertions validates
            raise ValueError(f"unhandled assertion type {kind}")
        results.append(
            {
                "type": kind,
                "config": params,
                "status": out["status"],
                "observed": out["observed"],
                "expected": out["expected"],
                "message": out["message"],
                "explanation": item["explanation"],
            }
        )
    counts = {s: sum(1 for r in results if r["status"] == s) for s in ("pass", "warn", "fail")}
    overall = "fail" if counts["fail"] else ("warn" if counts["warn"] else "pass")
    report = {
        "experiment_id": str(summary["experiment_id"]),
        "generated_at": manifest.utc_now_iso(),
        "harness_git_sha": str(summary.get("harness_git_sha") or runs[0]["harness_git_sha"]),
        "status": overall,
        "summary": counts,
        "assertions": results,
        "notes": None,
    }
    schema_validation.validate_gate_report(report)
    return report


def evaluate_experiment_dir(exp_dir: str | Path, *, write: bool = True) -> dict[str, Any]:
    exp_dir = Path(exp_dir)
    cfg_path = exp_dir / "experiment_config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing experiment config snapshot: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    summary_path = exp_dir / "experiment_summary.json"
    if summary_path.is_file():
        summary = manifest.read_json(summary_path)
        schema_validation.validate_experiment_summary(summary)
    else:
        summary = summarize_experiment(exp_dir, write=True)
    runs = load_run_manifests(exp_dir, validate=True)
    expected_ids = [str(r["run_id"]) for r in runs]
    if summary.get("run_ids") != expected_ids:
        raise ValueError(
            "experiment_summary.json is stale relative to runs/*/run_manifest.json; re-run summarize_runs.py"
        )
    report = evaluate_gate(config, runs, summary)
    if write:
        manifest.write_json(exp_dir / "gate_report.json", report)
    return report


def format_gate(report: dict[str, Any]) -> str:
    lines = [
        f"Gate 1 report for {report['experiment_id']}: status={report['status']} "
        f"(pass={report['summary']['pass']}, warn={report['summary']['warn']}, fail={report['summary']['fail']})"
    ]
    for i, a in enumerate(report["assertions"]):
        flag = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}[a["status"]]
        expl = f" | explanation: {a['explanation']}" if a.get("explanation") else ""
        lines.append(f"  [{i}] {flag} {a['type']}: {a['message']}{expl}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Gate 1 assertions for an experiment")
    parser.add_argument("experiment_dir", help="Path to benchmarks/results/<experiment_id>")
    args = parser.parse_args(argv)
    exp_dir = Path(args.experiment_dir)
    report = evaluate_experiment_dir(exp_dir, write=True)
    print(format_gate(report))
    print(f"wrote {exp_dir / 'gate_report.json'}")
    return 0 if report["status"] in ("pass", "warn") else 2


if __name__ == "__main__":
    raise SystemExit(main())

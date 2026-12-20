"""JSON Schema validation for the three benchmark artifacts.

Schemas live in ``schemas/`` at the repository root. Validation uses
jsonschema Draft 2020-12 with format checking (date-time, date).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_DIR = REPO_ROOT / "schemas"

SCHEMAS = {
    "run_manifest": "run_manifest.schema.json",
    "experiment_summary": "experiment_summary.schema.json",
    "gate_report": "gate_report.schema.json",
}


class SchemaValidationError(ValueError):
    """Raised when an artifact does not satisfy its JSON Schema."""


@lru_cache(maxsize=None)
def load_schema(name: str) -> dict[str, Any]:
    filename = SCHEMAS[name]
    with open(SCHEMA_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def _validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(load_schema(name), format_checker=FormatChecker())


def validate(instance: Any, name: str, *, label: str | None = None) -> None:
    """Validate ``instance`` against schema ``name``; raise with all errors."""
    validator = _validator(name)
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.absolute_path))
    if errors:
        lines = []
        for err in errors[:12]:
            path = "/".join(str(p) for p in err.absolute_path) or "<root>"
            lines.append(f"  - {path}: {err.message}")
        if len(errors) > 12:
            lines.append(f"  ... and {len(errors) - 12} more")
        what = label or name
        raise SchemaValidationError(f"{what} failed schema validation:\n" + "\n".join(lines))


def validate_run_manifest(instance: Any) -> None:
    validate(instance, "run_manifest", label="run_manifest.json")
    if not isinstance(instance, dict):
        return
    load = instance.get("load")
    if isinstance(load, dict):
        pattern = load.get("pattern")
        rate = load.get("open_loop_rate_per_s")
        if pattern == "sequential" and instance.get("concurrency") != 1:
            raise SchemaValidationError(
                "run_manifest.json: load.pattern=sequential requires concurrency=1"
            )
        if pattern == "open_loop" and rate is None:
            raise SchemaValidationError(
                "run_manifest.json: load.pattern=open_loop requires open_loop_rate_per_s"
            )
        if pattern in ("sequential", "closed_loop") and rate is not None:
            raise SchemaValidationError(
                f"run_manifest.json: load.pattern={pattern} requires open_loop_rate_per_s=null"
            )
    window = instance.get("measurement_window")
    if isinstance(window, dict):
        start, end = int(window.get("start_ns", 0)), int(window.get("end_ns", 0))
        if end < start:
            raise SchemaValidationError(
                "run_manifest.json: measurement_window.end_ns precedes start_ns"
            )
        expected_s = (end - start) / 1_000_000_000.0
        if abs(float(window.get("duration_s", 0.0)) - expected_s) > 1e-6:
            raise SchemaValidationError(
                "run_manifest.json: measurement_window.duration_s must equal "
                "(end_ns - start_ns) / 1e9"
            )


def validate_experiment_summary(instance: Any) -> None:
    validate(instance, "experiment_summary", label="experiment_summary.json")
    if isinstance(instance, dict):
        run_ids = instance.get("run_ids")
        repetitions = instance.get("repetitions")
        if isinstance(run_ids, list) and isinstance(repetitions, int):
            if repetitions != len(run_ids):
                raise SchemaValidationError(
                    "experiment_summary.json: repetitions must equal the number of run_ids "
                    f"({repetitions} != {len(run_ids)})"
                )


def validate_gate_report(instance: Any) -> None:
    validate(instance, "gate_report", label="gate_report.json")



def warn_explanations_missing(gate_report: dict[str, Any]) -> list[int]:
    """Indices of assertions with status 'warn' but no non-empty explanation."""
    missing = []
    for i, a in enumerate(gate_report.get("assertions", [])):
        if a.get("status") == "warn":
            expl = a.get("explanation")
            if not isinstance(expl, str) or not expl.strip():
                missing.append(i)
    return missing

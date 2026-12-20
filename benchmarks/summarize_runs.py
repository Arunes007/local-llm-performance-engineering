"""H0a summarizer: build experiment_summary.json from run_manifest.json files.

Usage:
    python benchmarks/summarize_runs.py <experiment_dir>

The summarizer is part of H0a (G2) and is not deferred to the H3 report
generator. It validates each run manifest and the produced summary against the
schemas in schemas/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import manifest, metrics, schema_validation


def load_run_manifests(exp_dir: str | Path, *, validate: bool = True) -> list[dict[str, Any]]:
    exp_dir = Path(exp_dir)
    runs_dir = exp_dir / "runs"
    paths = sorted(runs_dir.glob("*/run_manifest.json"))
    if not paths:
        raise FileNotFoundError(f"no run_manifest.json found under {runs_dir}")
    runs: list[dict[str, Any]] = []
    for p in paths:
        data = manifest.read_json(p)
        if validate:
            schema_validation.validate_run_manifest(data)
        runs.append(data)
    runs.sort(key=lambda m: (int(m["repetition_index"]), str(m["run_id"])))
    return runs


def summarize_experiment(exp_dir: str | Path, *, write: bool = True) -> dict[str, Any]:
    exp_dir = Path(exp_dir)
    runs = load_run_manifests(exp_dir)
    summary = metrics.summarize_runs(runs)
    summary["generated_at"] = manifest.utc_now_iso()
    schema_validation.validate_experiment_summary(summary)
    if write:
        manifest.write_json(exp_dir / "experiment_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize run manifests into experiment_summary.json")
    parser.add_argument("experiment_dir", help="Path to benchmarks/results/<experiment_id>")
    args = parser.parse_args(argv)
    exp_dir = Path(args.experiment_dir)
    summary = summarize_experiment(exp_dir, write=True)
    rls = summary["run_level_statistics"]
    print(
        f"{summary['experiment_id']}: repetitions={summary['repetitions']} "
        f"ttft_median_ms={rls['ttft_median_ms']:.3f} ttft_p95_ms={rls['ttft_p95_ms']:.3f} "
        f"tpot_median_ms={rls['tpot_median_ms']} tpot_p95_ms={rls['tpot_p95_ms']} "
        f"decode_tokens_per_sec_median={rls.get('decode_tokens_per_sec_median')} "
        f"throughput_tokens_per_sec_median={rls.get('throughput_tokens_per_sec_median')} "
        f"cv_tpot={summary['cv']['tpot']['value']}"
    )
    print(f"wrote {exp_dir / 'experiment_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

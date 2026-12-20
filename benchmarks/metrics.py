"""Pure metric functions for the Local LLM Inference Optimization & Performance
Engineering harness.

* TTFT: request dispatch -> arrival of the first content-bearing output chunk.
* TPOT: (t_last_token - t_first_token) / (output_tokens - 1) for one request.
  Returns None (N/A) when a request has fewer than two content-bearing chunks
  or fewer than two output tokens, because there are no inter-token intervals.
* Per-request generation rate (`decode_tokens_per_sec`): (N - 1) /
  (t_last_token - t_first_token) for one request, the reciprocal of TPOT.
  The run-level field is the median across measured requests; reported as
  N/A when TPOT is N/A.
* Aggregate throughput (`throughput_tokens_per_sec`): total output tokens /
  measurement window across all measured requests (includes queueing, prefill
  and gaps, unlike the per-request generation rate).
* Request-level p50/p95: percentile across measured requests within one run,
  computed with linear interpolation between order statistics.
* Run-level statistics: computed across repeated runs. The source statistic
  for TTFT/TPOT is each run's request-level p50 (ttft_p50_ms / tpot_p50_ms),
  never its request-level p95. Decode rate and throughput use each run's
  decode_tokens_per_sec / throughput_tokens_per_sec.
* CV: sample standard deviation (n - 1) / mean, returned as None when fewer
  than two values exist or the mean is zero. CV is descriptive, never a
  pass/fail threshold by itself. Population is explicit per artifact:
  run_manifest uses requests or tokens; experiment_summary uses runs only.

All intervals are computed from the same monotonic clock in nanoseconds and
converted to milliseconds for reporting.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence


def percentile(values: Iterable[float | None], q: float) -> float | None:
    """Linear-interpolated percentile (0-100), like numpy.percentile default.

    Returns None for an empty input. Values that are None are ignored.
    """
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile q must be in [0, 100], got {q}")
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] + (vals[hi] - vals[lo]) * frac


def median(values: Iterable[float | None]) -> float | None:
    return percentile(values, 50.0)


def cv(values: Iterable[float | None]) -> float | None:
    """Coefficient of variation: sample stdev (n-1) / mean.

    Requires at least two non-None values and a non-zero mean; otherwise None.
    """
    vals = [float(v) for v in values if v is not None]
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    if mean == 0.0:
        return None
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
    return math.sqrt(var) / mean


def ttft_ms(send_ns: int, first_token_ns: int) -> float:
    """Time from request dispatch to first content-bearing chunk, in ms."""
    if first_token_ns < send_ns:
        raise ValueError("first_token_ns precedes send_ns")
    return (first_token_ns - send_ns) / 1_000_000.0


def tpot_ms(
    first_token_ns: int,
    last_token_ns: int,
    output_tokens: int,
    content_chunks: int,
) -> float | None:
    """Time per output token after the first, or None (N/A).

    N/A when fewer than two output tokens or fewer than two content-bearing
    chunks were observed (one chunk has no inter-token interval to measure),
    or when timestamps do not advance.
    """
    if output_tokens < 2 or content_chunks < 2:
        return None
    dt_ns = last_token_ns - first_token_ns
    if dt_ns <= 0:
        return None
    return (dt_ns / 1_000_000.0) / (output_tokens - 1)


def per_request_tokens_per_sec(tpot_value_ms: float | None) -> float | None:
    """Reciprocal of TPOT in tokens/second, or None when TPOT is N/A."""
    if tpot_value_ms is None or tpot_value_ms <= 0:
        return None
    return 1000.0 / tpot_value_ms


def throughput_tokens_per_sec(total_output_tokens: int, window_ns: int) -> float | None:
    """Total output tokens / measurement window in seconds; None for empty window."""
    if window_ns <= 0:
        return None
    return total_output_tokens / (window_ns / 1_000_000_000.0)


def granularity_from_chunks(chunk_token_counts: Sequence[int]) -> str:
    """Classify client-observed timing granularity from content-bearing chunks.

    * one content-bearing chunk carrying multiple tokens -> chunk approximation
      (TPOT will be N/A because there is only one content-bearing chunk)
    * any content-bearing chunk carrying more than one token -> chunk approx.
    * otherwise each content-bearing chunk carries one token -> client_token
    """
    counts = [int(c) for c in chunk_token_counts]
    if not counts:
        return "client_chunk_approximation"
    if any(c > 1 for c in counts):
        return "client_chunk_approximation"
    return "client_token"


def _combine_granularity(granularities: Iterable[str | None]) -> str:
    present = {g for g in granularities if g}
    if not present:
        return "client_chunk_approximation"
    if len(present) == 1:
        return next(iter(present))
    # Mixed observations across requests: report the weakest client-side form.
    if "client_chunk_approximation" in present:
        return "client_chunk_approximation"
    if "server_instrumentation" in present:
        return "server_instrumentation"
    return "client_token"


def summarize_request_log(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute request-level statistics for one run from measured log rows.

    Every row must be a successful measured request with at least the fields
    written by benchmark_runner.py: ok, ttft_ms, tpot_ms, decode_tokens_per_sec,
    output_tokens, send_ns, last_token_ns, timing_granularity, token_counting.
    Raises ValueError when a measured request failed or the list is empty.
    """
    if not rows:
        raise ValueError("no measured requests to summarize")
    failed = [r for r in rows if not r.get("ok", False)]
    if failed:
        ids = ", ".join(str(r.get("request_id", "?")) for r in failed[:5])
        raise ValueError(f"{len(failed)} measured request(s) failed: {ids}")

    ttfts = [float(r["ttft_ms"]) for r in rows]
    tpots = [float(r["tpot_ms"]) for r in rows if r.get("tpot_ms") is not None]
    rates = [float(r["decode_tokens_per_sec"]) for r in rows if r.get("decode_tokens_per_sec") is not None]
    output_tokens = [int(r["output_tokens"]) for r in rows]

    total_tokens = sum(output_tokens)
    window_start = min(int(r["send_ns"]) for r in rows)
    window_end = max(int(r["last_token_ns"]) for r in rows)
    window_ns = window_end - window_start
    throughput = throughput_tokens_per_sec(total_tokens, window_ns)

    return {
        "ttft_p50_ms": percentile(ttfts, 50.0),
        "ttft_p95_ms": percentile(ttfts, 95.0),
        "tpot_p50_ms": percentile(tpots, 50.0),
        "tpot_p95_ms": percentile(tpots, 95.0),
        "decode_tokens_per_sec": median(rates),
        "throughput_tokens_per_sec": throughput,
        "cv": {
            "ttft": {"value": cv(ttfts), "population": "requests"},
            "tpot": {
                "value": cv(tpots) if len(tpots) >= 2 else None,
                "population": "requests",
            },
            "decode_tokens_per_sec": {
                "value": cv(rates) if len(rates) >= 2 else None,
                "population": "requests",
            },
        },
        "timing_granularity": _combine_granularity(r.get("timing_granularity") for r in rows),
        "token_counting": (
            "runtime_usage"
            if all(r.get("token_counting") == "runtime_usage" for r in rows)
            else "pinned_tokenizer"
        ),
        "requests_measured": len(rows),
        "requests_failed": 0,
        "output_tokens_total": total_tokens,
        "output_tokens_min": min(output_tokens),
        "output_tokens_max": max(output_tokens),
        "window_start_ns": window_start,
        "window_end_ns": window_end,
        "window_seconds": window_ns / 1_000_000_000.0,
        "request_level_ttft_ms": ttfts,
        "request_level_tpot_ms": [r.get("tpot_ms") for r in rows],
    }


def deterministic_outputs_identical(rows: Sequence[Mapping[str, Any]]) -> bool | None:
    """Compare output hashes only across requests that used the same prompt.

    Returns True/False when at least one prompt was used by two or more
    measured requests, or None when no prompt repeats (nothing to compare).
    """
    shas_by_prompt: dict[str, list[str]] = {}
    for r in rows:
        if r.get("output_sha256"):
            shas_by_prompt.setdefault(str(r.get("prompt_id")), []).append(str(r["output_sha256"]))
    repeated = [shas for shas in shas_by_prompt.values() if len(shas) >= 2]
    if not repeated:
        return None
    return all(len(set(shas)) == 1 for shas in repeated)


def summarize_runs(run_manifests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute run-level statistics (experiment_summary.json content).

    Source statistics (explicitly declared in ``aggregation.source_statistic``):
    * ttft: each run's request-level median ``ttft_p50_ms``.
    * tpot: each run's request-level median ``tpot_p50_ms``.
    * decode_tokens_per_sec: each run's median per-request rate.
    * throughput_tokens_per_sec: each run's aggregate tokens / window.

    * *_median_ms: median across runs of the per-run source statistic.
    * *_p95_ms: p95 across runs of the same per-run source statistic
      (never the request-level p95 stored in each run manifest).
    * cv: sample CV across runs (population = "runs") of the per-run source
      statistics for ttft, tpot, decode rate and throughput.
    """
    runs = sorted(run_manifests, key=lambda m: int(m["repetition_index"]))
    if not runs:
        raise ValueError("no run manifests to summarize")
    experiment_ids = {m["experiment_id"] for m in runs}
    if len(experiment_ids) != 1:
        raise ValueError(f"mixed experiment_id values: {sorted(experiment_ids)}")
    run_ids = [m["run_id"] for m in runs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("duplicate run_id in run manifests")
    rep_indices = [int(m["repetition_index"]) for m in runs]
    if len(set(rep_indices)) != len(rep_indices):
        raise ValueError("duplicate repetition_index in run manifests")

    ttfts = [float(m["ttft_p50_ms"]) for m in runs]
    tpots = [float(m["tpot_p50_ms"]) for m in runs if m.get("tpot_p50_ms") is not None]
    rates = [
        float(m["decode_tokens_per_sec"])
        for m in runs
        if m.get("decode_tokens_per_sec") is not None
    ]
    throughputs = [
        float(m["throughput_tokens_per_sec"])
        for m in runs
        if m.get("throughput_tokens_per_sec") is not None
    ]

    summary: dict[str, Any] = {
        "experiment_id": next(iter(experiment_ids)),
        "repetitions": len(runs),
        "run_ids": run_ids,
        "aggregation": {
            "level": "runs",
            "source_statistic": {
                "ttft": "run_manifest.ttft_p50_ms",
                "tpot": "run_manifest.tpot_p50_ms",
                "decode_tokens_per_sec": "run_manifest.decode_tokens_per_sec",
                "throughput_tokens_per_sec": "run_manifest.throughput_tokens_per_sec",
            },
        },
        "p95_basis": "runs",
        "run_level_statistics": {
            "ttft_median_ms": median(ttfts),
            "ttft_p95_ms": percentile(ttfts, 95.0),
            "tpot_median_ms": median(tpots) if tpots else None,
            "tpot_p95_ms": percentile(tpots, 95.0) if tpots else None,
            "decode_tokens_per_sec_median": median(rates) if rates else None,
            "throughput_tokens_per_sec_median": median(throughputs) if throughputs else None,
        },
        "cv": {
            "ttft": {
                "value": cv(ttfts) if len(ttfts) >= 2 else None,
                "population": "runs",
            },
            "tpot": {
                "value": cv(tpots) if len(tpots) >= 2 else None,
                "population": "runs",
            },
            "decode_tokens_per_sec": {
                "value": cv(rates) if len(rates) >= 2 else None,
                "population": "runs",
            },
            "throughput_tokens_per_sec": {
                "value": cv(throughputs) if len(throughputs) >= 2 else None,
                "population": "runs",
            },
        },
    }
    shas = {m.get("harness_git_sha") for m in runs if m.get("harness_git_sha")}
    if len(shas) == 1:
        summary["harness_git_sha"] = next(iter(shas))
    return summary


def relative_difference(a: float, b: float) -> float | None:
    """|a - b| / ((a + b) / 2); None when the mean is zero."""
    mean = (a + b) / 2.0
    if mean == 0:
        return None
    return abs(a - b) / abs(mean)

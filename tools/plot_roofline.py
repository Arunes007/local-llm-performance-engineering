#!/usr/bin/env python3
"""Generate the reference chart for a roofline experiment bundle.

Usage:
    python3 tools/plot_roofline.py [experiment_id]

Defaults to m1max_qwen7b_q4_roofline. Writes <experiment_dir>/chart.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

PROFILES = {
    "m1max_qwen7b_q4_roofline": {
        "platform": "Apple M1 Max 32 GB",
        "bar_ylim": 100,
        "run_ylim": (40, 95),
        "legend_loc": "center right",
    },
    "h1n_rtx4090_qwen7b_q4_roofline": {
        "platform": "NVIDIA GeForce RTX 4090 24 GB · CUDA",
        "bar_ylim": 250,
        "run_ylim": (150, 240),
        "legend_loc": "lower right",
    },
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        nargs="?",
        default="m1max_qwen7b_q4_roofline",
        choices=sorted(PROFILES),
        help="experiment id under benchmarks/results/",
    )
    args = parser.parse_args(argv)
    exp_dir = RESULTS_DIR / args.experiment
    profile = PROFILES[args.experiment]

    summary = json.loads((exp_dir / "experiment_summary.json").read_text())
    roof = json.loads((exp_dir / "roofline_estimate.json").read_text())
    runs = []
    for rid in summary["run_ids"]:
        m = json.loads((exp_dir / "runs" / rid / "run_manifest.json").read_text())
        runs.append(m)

    ideal = float(roof["decode_batch1"]["theoretical_tokens_per_sec"])
    measured = float(summary["run_level_statistics"]["decode_tokens_per_sec_median"])
    run_rates = [float(m["decode_tokens_per_sec"]) for m in runs]
    ratio = measured / ideal
    peak_rss_gb = max(int(m["peak_memory"]["value_bytes"]) for m in runs) / 1e9
    device_peaks = [m.get("device_memory") for m in runs if m.get("device_memory")]
    peak_vram_gb = max(int(d["value_bytes"]) for d in device_peaks) / 1e9 if device_peaks else None
    requests_per_run = int(runs[0]["requests_per_run"]) if runs else 0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})

    bars = ax1.bar(
        [
            f"Idealized first-order estimate\n({roof['inputs']['memory_bandwidth_gbps']:g} GB/s ÷ "
            f"{roof['decode_batch1']['bytes_read_per_token'] / 1e9:.2f} GB/token)",
            f"Measured median\n(llama.cpp, {len(runs)} runs × {requests_per_run} requests)",
        ],
        [ideal, measured],
        color=["#9aa7b8", "#2b6cb0"],
        width=0.62,
    )
    ax1.errorbar(
        [1], [measured],
        yerr=[[measured - min(run_rates)], [max(run_rates) - measured]],
        fmt="none", ecolor="#1a365d", elinewidth=1.6, capsize=5,
    )
    for bar, v in zip(bars, [ideal, measured]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.1f} tok/s", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, profile["bar_ylim"])
    ax1.set_ylabel("tokens per second (per-request generation rate)")
    ax1.set_title(f"Measured / idealized estimate = {ratio:.2f}×", fontsize=12)
    ax1.grid(axis="y", alpha=0.25)
    ax1.set_axisbelow(True)

    order = list(range(1, len(run_rates) + 1))
    ax2.plot(order, run_rates, marker="o", color="#2b6cb0", linewidth=1.8, label="per-run median tokens/s")
    ax2.axhline(ideal, color="#9aa7b8", linestyle="--", linewidth=1.5, label=f"idealized estimate {ideal:.1f}")
    ax2.axhline(measured, color="#2b6cb0", linestyle=":", linewidth=1.2, label=f"run-level median {measured:.2f}")
    ax2.set_xlabel("repetition (run index)")
    ax2.set_ylabel("tokens per second")
    ax2.set_ylim(*profile["run_ylim"])
    ax2.set_xticks(order)
    ax2.set_title(
        f"{len(runs)} runs: CV of decode tokens/s = {summary['cv']['decode_tokens_per_sec']['value'] * 100:.2f}% (target ≤ 5%, warn)",
        fontsize=10.5,
    )
    ax2.grid(alpha=0.25)
    ax2.legend(loc=profile["legend_loc"], fontsize=8.5)

    fig.suptitle(
        "Qwen2.5-7B-Instruct Q4_K_M · llama.cpp 9000 (1a03cf47f) · "
        f"{profile['platform']} · batch 1 · 512-token prompt · 128 generated tokens",
        fontsize=10,
    )
    ratio_note = (
        "Ratio = measured median / idealized first-order estimate "
        "(not bandwidth utilization or memory efficiency)."
    )
    source_line = (
        f"Source: {exp_dir.relative_to(REPO_ROOT)} (run_manifest.json ×{len(runs)}, "
        f"experiment_summary.json, roofline_estimate.json)."
    )
    if peak_vram_gb is None:
        footer = (
            f"{source_line}\n{ratio_note}\n"
            f"Process RSS peak {peak_rss_gb:.2f} GB (not device VRAM). "
            "Errors are min–max of run-level medians."
        )
    else:
        footer = (
            f"{source_line}\n{ratio_note}\n"
            f"Process host-RAM RSS peak {peak_rss_gb:.2f} GB; device VRAM peak "
            f"{peak_vram_gb:.2f} GB (separate scopes, not equivalent). "
            "Errors are min–max of run-level medians."
        )
    bottom = 0.11
    fig.text(0.01, 0.01, footer, fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0, bottom, 1, 0.94))
    out = exp_dir / "chart.png"
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for benchmarks/metrics.py (stdlib unittest; also pytest-compatible)."""

from __future__ import annotations

import math
import unittest

from benchmarks import metrics


def _row(i, ttft=100.0, tpot=20.0, send_ns=0, last_ns=1_000_000_000, tokens=128,
         granularity="client_token", counting="runtime_usage", ok=True):
    row = {
        "request_id": f"r{i}",
        "ok": ok,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "decode_tokens_per_sec": (1000.0 / tpot) if tpot is not None else None,
        "output_tokens": tokens,
        "send_ns": send_ns,
        "last_token_ns": last_ns,
        "timing_granularity": granularity,
        "token_counting": counting,
    }
    return row


class PercentileTests(unittest.TestCase):
    def test_linear_interpolation(self):
        self.assertEqual(metrics.percentile([10, 20, 30, 40], 50), 25.0)
        self.assertAlmostEqual(metrics.percentile([10, 20, 30, 40], 95), 38.5)
        self.assertEqual(metrics.percentile([7], 95), 7)
        self.assertEqual(metrics.percentile([1, 2, 3], 0), 1)
        self.assertEqual(metrics.percentile([1, 2, 3], 100), 3)

    def test_ignores_none_and_empty(self):
        self.assertIsNone(metrics.percentile([], 50))
        self.assertEqual(metrics.percentile([None, 4.0, None, 8.0], 50), 6.0)

    def test_rejects_bad_q(self):
        with self.assertRaises(ValueError):
            metrics.percentile([1, 2], 101)


class CvTests(unittest.TestCase):
    def test_sample_cv(self):
        vals = [10.0, 12.0, 14.0]
        mean = 12.0
        var = ((4 + 0 + 4) / 2)
        self.assertAlmostEqual(metrics.cv(vals), math.sqrt(var) / mean)

    def test_cv_requires_two_and_nonzero_mean(self):
        self.assertIsNone(metrics.cv([5.0]))
        self.assertIsNone(metrics.cv([]))
        self.assertIsNone(metrics.cv([0.0, 0.0]))
        self.assertIsNone(metrics.cv([None, None]))


class TimingTests(unittest.TestCase):
    def test_ttft(self):
        self.assertEqual(metrics.ttft_ms(1_000_000, 251_000_000), 250.0)
        with self.assertRaises(ValueError):
            metrics.ttft_ms(10, 5)

    def test_tpot(self):
        # 4 tokens over 3 intervals of 20 ms
        self.assertAlmostEqual(metrics.tpot_ms(0, 60_000_000, 4, 4), 20.0)
        # one chunk carrying all tokens -> N/A even with N > 1
        self.assertIsNone(metrics.tpot_ms(0, 60_000_000, 4, 1))
        # single token -> N/A
        self.assertIsNone(metrics.tpot_ms(0, 60_000_000, 1, 1))
        # zero elapsed -> N/A
        self.assertIsNone(metrics.tpot_ms(5, 5, 4, 4))

    def test_rate_and_throughput(self):
        self.assertAlmostEqual(metrics.per_request_tokens_per_sec(20.0), 50.0)
        self.assertIsNone(metrics.per_request_tokens_per_sec(None))
        self.assertAlmostEqual(metrics.throughput_tokens_per_sec(300, 2_000_000_000), 150.0)
        self.assertIsNone(metrics.throughput_tokens_per_sec(10, 0))

    def test_granularity(self):
        self.assertEqual(metrics.granularity_from_chunks([1, 1, 1]), "client_token")
        self.assertEqual(metrics.granularity_from_chunks([2, 1]), "client_chunk_approximation")
        self.assertEqual(metrics.granularity_from_chunks([7]), "client_chunk_approximation")
        self.assertEqual(metrics.granularity_from_chunks([]), "client_chunk_approximation")


class SummarizeRequestLogTests(unittest.TestCase):
    def test_request_level_summary(self):
        rows = [
            _row(0, ttft=100.0, tpot=20.0, send_ns=0, last_ns=1_000_000_000, tokens=101),
            _row(1, ttft=120.0, tpot=22.0, send_ns=1_100_000_000, last_ns=2_100_000_000, tokens=101),
        ]
        s = metrics.summarize_request_log(rows)
        self.assertEqual(s["ttft_p50_ms"], 110.0)
        self.assertAlmostEqual(s["ttft_p95_ms"], 119.0)
        self.assertEqual(s["tpot_p50_ms"], 21.0)
        self.assertAlmostEqual(s["tpot_p95_ms"], 21.9)
        self.assertAlmostEqual(s["decode_tokens_per_sec"], (50.0 + 1000.0 / 22.0) / 2)
        # window = 2.1 s, total 202 tokens
        self.assertAlmostEqual(s["throughput_tokens_per_sec"], 202 / 2.1)
        self.assertEqual(s["cv"]["ttft"]["population"], "requests")
        self.assertAlmostEqual(s["cv"]["ttft"]["value"],
                               (math.sqrt(2) * 10) / 110.0)
        self.assertEqual(s["cv"]["decode_tokens_per_sec"]["population"], "requests")
        self.assertEqual(s["timing_granularity"], "client_token")
        self.assertEqual(s["token_counting"], "runtime_usage")
        self.assertEqual(s["requests_measured"], 2)
        self.assertEqual(s["output_tokens_total"], 202)

    def test_tpot_na_when_all_none(self):
        rows = [
            _row(0, tpot=None, tokens=64, granularity="client_chunk_approximation"),
            _row(1, tpot=None, tokens=64, granularity="client_chunk_approximation"),
        ]
        s = metrics.summarize_request_log(rows)
        self.assertIsNone(s["tpot_p50_ms"])
        self.assertIsNone(s["tpot_p95_ms"])
        self.assertIsNone(s["cv"]["tpot"]["value"])
        self.assertEqual(s["timing_granularity"], "client_chunk_approximation")

    def test_rejects_failed_and_empty(self):
        with self.assertRaises(ValueError):
            metrics.summarize_request_log([])
        with self.assertRaises(ValueError):
            metrics.summarize_request_log([_row(0, ok=False)])


class SummarizeRunsTests(unittest.TestCase):
    def test_run_level_summary(self):
        runs = [
            {"run_id": "r1", "experiment_id": "e", "repetition_index": 0,
             "ttft_p50_ms": 100.0, "tpot_p50_ms": 20.0, "decode_tokens_per_sec": 50.0,
             "throughput_tokens_per_sec": 48.0, "harness_git_sha": "a" * 40},
            {"run_id": "r2", "experiment_id": "e", "repetition_index": 1,
             "ttft_p50_ms": 110.0, "tpot_p50_ms": 22.0, "decode_tokens_per_sec": 45.45,
             "throughput_tokens_per_sec": 44.0, "harness_git_sha": "a" * 40},
            {"run_id": "r3", "experiment_id": "e", "repetition_index": 2,
             "ttft_p50_ms": 120.0, "tpot_p50_ms": 24.0, "decode_tokens_per_sec": 41.67,
             "throughput_tokens_per_sec": 41.0, "harness_git_sha": "a" * 40},
        ]
        s = metrics.summarize_runs(runs)
        self.assertEqual(s["repetitions"], 3)
        self.assertEqual(s["run_ids"], ["r1", "r2", "r3"])
        self.assertEqual(s["aggregation"], {
            "level": "runs",
            "source_statistic": {
                "ttft": "run_manifest.ttft_p50_ms",
                "tpot": "run_manifest.tpot_p50_ms",
                "decode_tokens_per_sec": "run_manifest.decode_tokens_per_sec",
                "throughput_tokens_per_sec": "run_manifest.throughput_tokens_per_sec",
            },
        })
        self.assertEqual(s["p95_basis"], "runs")
        rls = s["run_level_statistics"]
        self.assertEqual(rls["ttft_median_ms"], 110.0)
        self.assertAlmostEqual(rls["ttft_p95_ms"], 119.0)
        self.assertEqual(rls["tpot_median_ms"], 22.0)
        self.assertAlmostEqual(rls["tpot_p95_ms"], 23.8)
        self.assertAlmostEqual(rls["decode_tokens_per_sec_median"], 45.45)
        self.assertEqual(rls["throughput_tokens_per_sec_median"], 44.0)
        self.assertEqual(s["cv"]["tpot"]["population"], "runs")
        self.assertAlmostEqual(s["cv"]["tpot"]["value"], metrics.cv([20.0, 22.0, 24.0]))
        self.assertEqual(s["cv"]["decode_tokens_per_sec"]["population"], "runs")
        self.assertEqual(s["cv"]["throughput_tokens_per_sec"]["population"], "runs")
        self.assertEqual(s["harness_git_sha"], "a" * 40)

    def test_preserves_repetition_order_and_rejects_bad_input(self):
        runs = [
            {"run_id": "r2", "experiment_id": "e", "repetition_index": 1,
             "ttft_p50_ms": 1.0, "tpot_p50_ms": 1.0, "decode_tokens_per_sec": 1.0},
            {"run_id": "r1", "experiment_id": "e", "repetition_index": 0,
             "ttft_p50_ms": 1.0, "tpot_p50_ms": 1.0, "decode_tokens_per_sec": 1.0},
        ]
        s = metrics.summarize_runs(runs)
        self.assertEqual(s["run_ids"], ["r1", "r2"])
        self.assertEqual(s["cv"]["tpot"]["value"], 0.0)
        with self.assertRaises(ValueError):
            metrics.summarize_runs([])
        with self.assertRaises(ValueError):
            metrics.summarize_runs([runs[0], {**runs[1], "experiment_id": "other"}])
        with self.assertRaises(ValueError):
            metrics.summarize_runs([runs[0], {**runs[1], "run_id": "r2"}])

    def test_deterministic_outputs_identical_groups_by_prompt(self):
        rows = [
            {"prompt_id": "p1", "output_sha256": "a"},
            {"prompt_id": "p2", "output_sha256": "b"},
        ]
        self.assertIsNone(metrics.deterministic_outputs_identical(rows))
        rows.append({"prompt_id": "p1", "output_sha256": "a"})
        self.assertTrue(metrics.deterministic_outputs_identical(rows))
        rows.append({"prompt_id": "p1", "output_sha256": "c"})
        self.assertFalse(metrics.deterministic_outputs_identical(rows))

    def test_relative_difference(self):
        self.assertAlmostEqual(metrics.relative_difference(100.0, 110.0), 10.0 / 105.0)
        self.assertEqual(metrics.relative_difference(5.0, 5.0), 0.0)
        self.assertIsNone(metrics.relative_difference(5.0, -5.0))


if __name__ == "__main__":
    unittest.main()

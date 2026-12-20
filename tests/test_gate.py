"""Tests for benchmarks/gate.py (assertion normalization and evaluation)."""

from __future__ import annotations

import unittest

from benchmarks import gate, metrics, schema_validation as sv
from tests.helpers import make_run_manifest


def _runs_and_summary(runs):
    return runs, metrics.summarize_runs(runs)


class NormalizeAssertionsTests(unittest.TestCase):
    def test_compact_and_explicit_forms(self):
        out = gate.normalize_assertions(
            [
                {"ratio_in_range": [0.45, 0.75], "metric": "decode_tokens_per_sec", "reference": 84.9,
                 "severity": "warn", "explanation": "Idealized roofline is an upper bound."},
                {"type": "field_present", "fields": ["hardware", "runtime_version"]},
                {"cv_at_most": 0.05, "metric": "tpot", "severity": "warn"},
                {"relative_difference_at_most": 0.1, "metric": "decode_tokens_per_sec", "severity": "warn"},
                {"value_in_range": [10, 200], "metric": "ttft", "severity": "warn"},
            ],
            predictions={},
        )
        self.assertEqual([a["type"] for a in out], [
            "ratio_in_range", "field_present", "cv_at_most",
            "relative_difference_at_most", "value_in_range",
        ])
        self.assertEqual(out[0]["config"], {
            "metric": "decode_tokens_per_sec", "reference": 84.9, "low": 0.45, "high": 0.75, "severity": "warn",
        })
        self.assertEqual(out[0]["explanation"], "Idealized roofline is an upper bound.")
        self.assertEqual(out[1]["config"], {"fields": ["hardware", "runtime_version"]})
        self.assertEqual(out[2]["config"], {"metric": "tpot", "max": 0.05, "severity": "warn"})

    def test_reference_from_predictions(self):
        out = gate.normalize_assertions(
            [{"ratio_in_range": [0.5, 0.9], "severity": "warn"}],
            predictions={"decode_tokens_per_sec": 80.0},
        )
        self.assertEqual(out[0]["config"]["reference"], 80.0)
        self.assertEqual(out[0]["config"]["metric"], "decode_tokens_per_sec")

    def test_invalid_assertions(self):
        bad_cases = [
            [{}],
            [{"unknown_kind": 1}],
            [{"field_present": []}],
            [{"field_present": ["x"], "severity": "warn"}],
            [{"ratio_in_range": [0.5, 0.9]}]  # no reference and no prediction
            ,
            [{"ratio_in_range": [0.9, 0.5], "reference": 1.0}],
            [{"ratio_in_range": [0.5, 0.9], "reference": -1.0}],
            [{"value_in_range": [1, 2], "metric": "bogus"}],
            [{"cv_at_most": -1}],
            [{"relative_difference_at_most": 0.1, "metric": "bogus"}],
            [{"cv_at_most": 0.1, "metric": "bogus"}],
            [{"cv_at_most": 0.1, "severity": "hard"}],
            [{"field_present": ["x"], "type": "field_present"}],  # both explicit and compact
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    gate.normalize_assertions(raw, predictions={})


class EvaluateGateTests(unittest.TestCase):
    def _runs(self, r1=50.0, r2=51.0, tpot1=20.0, tpot2=20.4, ttft1=100.0, ttft2=102.0):
        runs = [
            make_run_manifest("e__run_01", "e", 0, decode_tokens_per_sec=r1, tpot_p50_ms=tpot1, ttft_p50_ms=ttft1),
            make_run_manifest("e__run_02", "e", 1, decode_tokens_per_sec=r2, tpot_p50_ms=tpot2, ttft_p50_ms=ttft2),
        ]
        return _runs_and_summary(runs)

    def test_all_pass(self):
        runs, summary = self._runs()
        report = gate.evaluate_gate(
            {
                "assertions": [
                    {"field_present": ["hardware", "runtime_version"]},
                    {"ratio_in_range": [0.5, 0.7], "reference": 84.9, "severity": "warn"},
                    {"value_in_range": [90, 110], "metric": "ttft", "severity": "warn"},
                    {"relative_difference_at_most": 0.05, "metric": "decode_tokens_per_sec", "severity": "warn"},
                    {"cv_at_most": 0.05, "metric": "tpot", "severity": "warn"},
                ]
            },
            runs,
            summary,
        )
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["summary"], {"pass": 5, "warn": 0, "fail": 0})
        sv.validate_gate_report(report)
        self.assertEqual(sv.warn_explanations_missing(report), [])
        ratio = report["assertions"][1]
        self.assertAlmostEqual(ratio["observed"]["ratio"], (50.5 / 84.9), places=3)

    def test_warn_and_explanation_handling(self):
        runs, summary = self._runs(r1=30.0, r2=30.5)  # ratio ~0.36 below 0.45
        report = gate.evaluate_gate(
            {
                "assertions": [
                    {"ratio_in_range": [0.45, 0.75], "reference": 84.9, "severity": "warn"},
                    {"field_present": ["hardware"]},
                ]
            },
            runs,
            summary,
        )
        self.assertEqual(report["status"], "warn")
        self.assertEqual(report["assertions"][0]["status"], "warn")
        self.assertEqual(sv.warn_explanations_missing(report), [0])
        # Adding the explanation in config and re-evaluating clears the release flag.
        report2 = gate.evaluate_gate(
            {
                "assertions": [
                    {"ratio_in_range": [0.45, 0.75], "reference": 84.9, "severity": "warn",
                     "explanation": "Measured rate is 36% of the idealized roofline; thermal state was stable."},
                ]
            },
            runs,
            summary,
        )
        self.assertEqual(report2["status"], "warn")
        self.assertEqual(sv.warn_explanations_missing(report2), [])

    def test_ratio_fail_when_severity_fail(self):
        runs, summary = self._runs(r1=30.0, r2=30.5)
        report = gate.evaluate_gate(
            {"assertions": [{"ratio_in_range": [0.45, 0.75], "reference": 84.9, "severity": "fail"},
                            {"field_present": ["hardware"]}]},
            runs,
            summary,
        )
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["assertions"][0]["status"], "fail")

    def test_missing_field_fails(self):
        runs, summary = self._runs()
        del runs[1]["hardware"]["chip"]
        report = gate.evaluate_gate({"assertions": [{"field_present": ["hardware.chip"]}]}, runs, summary)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["assertions"][0]["observed"]["missing"],
                         [{"run_id": "e__run_02", "field": "hardware.chip"}])

    def test_relative_difference_and_cv(self):
        runs, summary = self._runs(r1=50.0, r2=56.0, tpot1=20.0, tpot2=22.0)
        report = gate.evaluate_gate(
            {
                "assertions": [
                    {"relative_difference_at_most": 0.05, "metric": "decode_tokens_per_sec", "severity": "warn"},
                    {"cv_at_most": 0.05, "metric": "tpot", "severity": "warn"},
                ]
            },
            runs,
            summary,
        )
        self.assertEqual(report["status"], "warn")
        self.assertEqual(report["assertions"][0]["status"], "warn")
        self.assertEqual(report["assertions"][1]["status"], "warn")
        rd = report["assertions"][0]["observed"]["relative_difference"]
        self.assertAlmostEqual(rd, 6.0 / 53.0)
        cv_obs = report["assertions"][1]["observed"]["cv"]
        self.assertAlmostEqual(cv_obs, metrics.cv([20.0, 22.0]))

    def test_relative_difference_needs_two_runs(self):
        runs = [make_run_manifest("e__run_01", "e", 0)]
        summary = metrics.summarize_runs(runs)
        report = gate.evaluate_gate(
            {"assertions": [
                {"relative_difference_at_most": 0.05, "metric": "decode_tokens_per_sec", "severity": "warn"},
                {"cv_at_most": 0.05, "metric": "tpot", "severity": "warn"},
            ]},
            runs,
            summary,
        )
        self.assertEqual(report["status"], "fail")
        self.assertIn("at least two runs", report["assertions"][0]["message"])
        self.assertIn("unavailable", report["assertions"][1]["message"])

    def test_tpot_na_fails_ratio(self):
        runs = [
            make_run_manifest("e__run_01", "e", 0, tpot_p50_ms=None, tpot_p95_ms=None),
            make_run_manifest("e__run_02", "e", 1, tpot_p50_ms=None, tpot_p95_ms=None),
        ]
        summary = metrics.summarize_runs(runs)
        report = gate.evaluate_gate(
            {"assertions": [{"value_in_range": [1, 100], "metric": "tpot", "severity": "warn"}]},
            runs,
            summary,
        )
        self.assertEqual(report["assertions"][0]["status"], "fail")
        self.assertIn("unavailable", report["assertions"][0]["message"])

    def test_aggregate_status_precedence(self):
        runs, summary = self._runs(r1=50.0, r2=56.0)
        report = gate.evaluate_gate(
            {"assertions": [
                {"cv_at_most": 0.01, "metric": "tpot", "severity": "warn"},
                {"field_present": ["nonexistent_field"]},
            ]},
            runs,
            summary,
        )
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["summary"], {"pass": 0, "warn": 1, "fail": 1})


if __name__ == "__main__":
    unittest.main()

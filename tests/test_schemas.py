"""Schema validation tests: valid/invalid manifests, summary, gate report."""

from __future__ import annotations

import copy
import unittest

from benchmarks import metrics, schema_validation as sv
from tests.helpers import CHAT_TEMPLATE_SHA, make_model_record, make_run_manifest


class SchemaTestCase(unittest.TestCase):
    def assertInvalid(self, instance, name):
        with self.assertRaises(sv.SchemaValidationError):
            sv.validate(instance, name)


class RunManifestSchemaTests(SchemaTestCase):
    def test_valid(self):
        sv.validate_run_manifest(make_run_manifest())

    def test_device_memory_record(self):
        m = make_run_manifest(
            device_memory={
                "value_bytes": 8_000_000_000,
                "memory_type": "vram",
                "source": "nvidia-smi",
                "scope": "device",
                "samples": 12,
            }
        )
        sv.validate_run_manifest(m)
        bad = make_run_manifest(device_memory={
            "value_bytes": 8_000_000_000, "memory_type": "unified_memory",
            "source": "nvidia-smi", "scope": "device",
        })
        self.assertInvalid(bad, "run_manifest")
        bad2 = make_run_manifest(device_memory={
            "value_bytes": 8_000_000_000, "memory_type": "vram",
            "source": "nvidia-smi", "scope": "host",
        })
        self.assertInvalid(bad2, "run_manifest")
        # A device_memory record missing a required key is rejected.
        bad3 = make_run_manifest(device_memory={"value_bytes": 1, "memory_type": "vram", "scope": "device"})
        self.assertInvalid(bad3, "run_manifest")

    def test_accepts_null_tpot_and_throughput(self):
        m = make_run_manifest(
            tpot_p50_ms=None,
            tpot_p95_ms=None,
            decode_tokens_per_sec=None,
            throughput_tokens_per_sec=None,
            timing_granularity="client_chunk_approximation",
        )
        m["cv"]["tpot"]["value"] = None
        m["cv"]["decode_tokens_per_sec"]["value"] = None
        sv.validate_run_manifest(m)

    def test_missing_required_fields_fail(self):
        required = [
            "run_id", "experiment_id", "repetition_index", "timestamp", "harness_git_sha",
            "models", "runtime", "runtime_version", "runtime_config", "hardware",
            "prompt_tokens", "generation_tokens", "context_length", "sampling",
            "warmup_requests", "requests_per_run", "state", "deterministic", "seed",
            "concurrency", "load", "measurement_window", "timing_granularity",
            "token_counting", "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms", "tpot_p95_ms",
            "decode_tokens_per_sec", "throughput_tokens_per_sec", "peak_memory", "cv",
            "p95_basis",
        ]
        for field in required:
            m = make_run_manifest()
            del m[field]
            with self.subTest(field=field):
                self.assertInvalid(m, "run_manifest")

    def test_models_array_requires_exactly_one_primary(self):
        # Primary + a secondary (e.g. a speculative-decoding draft) is valid.
        both = make_run_manifest(models=[
            make_model_record("primary"),
            make_model_record(
                "secondary",
                purpose="draft",
                model_id="Qwen/Qwen2.5-0.5B-Instruct",
                model_revision="secondary-rev",
                tokenizer_revision="secondary-rev",
                chat_template_sha=CHAT_TEMPLATE_SHA,
            ),
        ])
        sv.validate_run_manifest(both)
        # Zero primary entries (only secondary, or empty) is invalid.
        self.assertInvalid(
            make_run_manifest(models=[make_model_record("secondary")]), "run_manifest"
        )
        self.assertInvalid(make_run_manifest(models=[]), "run_manifest")
        # Two primary entries are invalid.
        self.assertInvalid(
            make_run_manifest(models=[make_model_record("primary"), make_model_record("primary")]),
            "run_manifest",
        )
        # Model fields must live inside models[], not at top level.
        flat = make_run_manifest(model_id="Qwen/Qwen2.5-7B-Instruct")
        self.assertInvalid(flat, "run_manifest")
        self.assertNotIn("role", make_run_manifest())

    def test_invalid_values(self):
        cases = {
            "harness_git_sha": {"harness_git_sha": "unknown"},
            "model_role": {"models": [make_model_record("tertiary")]},
            "model_missing_quant": {"models": [{k: v for k, v in make_model_record().items()
                                                if k != "quant"}]},
            "model_missing_provenance": {"models": [{k: v for k, v in make_model_record().items()
                                                      if k != "quant_source"}]},
            "model_missing_source_files": {"models": [make_model_record(quant_source={
                "repo": "r", "revision": "x", "files": []})]},
            "chat_template_sha": {"models": [make_model_record(chat_template_sha="abc")]},
            "timing_granularity": {"timing_granularity": "wallclock"},
            "token_counting": {"token_counting": "estimate"},
            "p95_basis": {"p95_basis": "gpus"},
            "p95_basis_runs": {"p95_basis": "runs"},
            "negative_ttft": {"ttft_p50_ms": -1.0},
            "state": {"state": "warm"},
            "requests_zero": {"requests_per_run": 0},
            "concurrency_zero": {"concurrency": 0},
            "timestamp": {"timestamp": "not-a-date"},
            "memory_type": {"peak_memory": {"value_bytes": 1, "memory_type": "ssd", "source": "x", "scope": "process"}},
            "scope": {"peak_memory": {"value_bytes": 1, "memory_type": "unified_memory", "source": "x", "scope": "host"}},
            "cv_population": {"cv": {"ttft": {"value": 0.1, "population": "requests"},
                                     "tpot": {"value": 0.1, "population": "bogus"}}},
            "cv_population_runs": {"cv": {"ttft": {"value": 0.1, "population": "runs"}}},
            "hardware_platform": {"hardware": {"platform": "windows", "chip": "x", "gpu_name": None,
                                                "memory_bytes": 1, "os_version": "x",
                                                "driver_version": None, "cuda_version": None}},
            "hardware_memory": {"hardware": {"platform": "cpu", "chip": "x", "gpu_name": None,
                                              "memory_bytes": 0, "os_version": "x",
                                              "driver_version": None, "cuda_version": None}},
            "sampling_missing": {"sampling": {"temperature": 0.0, "top_p": 1.0}},
            "quant_source_bad_sha": {"models": [make_model_record(quant_source={
                "repo": "r", "revision": "x",
                "files": [{"name": "a.gguf", "size_bytes": 1, "sha256": "xyz"}],
            })]},
        }
        for name, overrides in cases.items():
            m = make_run_manifest(**overrides)
            with self.subTest(case=name):
                self.assertInvalid(m, "run_manifest")

    def test_load_pattern_and_concurrency_constraints(self):
        ok_open = make_run_manifest(
            concurrency=4,
            load={"pattern": "open_loop", "open_loop_rate_per_s": 2.5},
        )
        sv.validate_run_manifest(ok_open)
        ok_closed = make_run_manifest(
            concurrency=4,
            load={"pattern": "closed_loop", "open_loop_rate_per_s": None},
        )
        sv.validate_run_manifest(ok_closed)
        bad_cases = {
            "sequential_concurrency_2": {
                "concurrency": 2,
                "load": {"pattern": "sequential", "open_loop_rate_per_s": None},
            },
            "sequential_with_rate": {
                "concurrency": 1,
                "load": {"pattern": "sequential", "open_loop_rate_per_s": 1.0},
            },
            "closed_loop_with_rate": {
                "concurrency": 2,
                "load": {"pattern": "closed_loop", "open_loop_rate_per_s": 2.0},
            },
            "open_loop_without_rate": {
                "concurrency": 2,
                "load": {"pattern": "open_loop", "open_loop_rate_per_s": None},
            },
            "open_loop_zero_rate": {
                "concurrency": 2,
                "load": {"pattern": "open_loop", "open_loop_rate_per_s": 0},
            },
            "unknown_pattern": {
                "concurrency": 2,
                "load": {"pattern": "burst", "open_loop_rate_per_s": None},
            },
        }
        for name, overrides in bad_cases.items():
            with self.subTest(case=name):
                with self.assertRaises(sv.SchemaValidationError):
                    sv.validate_run_manifest(make_run_manifest(**overrides))

    def test_measurement_window_constraints(self):
        sv.validate_run_manifest(make_run_manifest(
            measurement_window={"start_ns": 1_000, "end_ns": 2_500_000_000, "duration_s": 2.499999}
        ))
        bad_windows = [
            {"start_ns": 0, "end_ns": 1_000_000_000, "duration_s": 1.5},
            {"start_ns": 2_000_000_000, "end_ns": 1_000_000_000, "duration_s": -1.0},
            {"start_ns": 0, "end_ns": 1_000_000_000},
        ]
        for window in bad_windows:
            with self.subTest(window=window):
                with self.assertRaises(sv.SchemaValidationError):
                    sv.validate_run_manifest(make_run_manifest(measurement_window=window))


class SummarySchemaTests(SchemaTestCase):
    def _summary(self):
        runs = [
            make_run_manifest("r1", "e", 0),
            make_run_manifest("r2", "e", 1, tpot_p50_ms=21.0, ttft_p50_ms=105.0,
                              decode_tokens_per_sec=47.6),
        ]
        s = metrics.summarize_runs(runs)
        s["generated_at"] = "2026-12-19T00:00:00Z"
        return s

    def test_valid_and_invalid(self):
        s = self._summary()
        sv.validate_experiment_summary(s)
        self.assertEqual(s["p95_basis"], "runs")
        self.assertEqual(s["aggregation"]["source_statistic"]["ttft"], "run_manifest.ttft_p50_ms")
        bad = copy.deepcopy(s)
        del bad["run_level_statistics"]["tpot_median_ms"]
        self.assertInvalid(bad, "experiment_summary")
        bad2 = copy.deepcopy(s)
        bad2["cv"]["tpot"]["population"] = "requests"
        self.assertInvalid(bad2, "experiment_summary")
        bad3 = copy.deepcopy(s)
        bad3["cv"]["tpot"]["population"] = "runs"
        bad3["p95_basis"] = "requests"
        self.assertInvalid(bad3, "experiment_summary")
        bad4 = copy.deepcopy(s)
        bad4["aggregation"]["source_statistic"]["ttft"] = "run_manifest.ttft_p95_ms"
        self.assertInvalid(bad4, "experiment_summary")
        bad5 = copy.deepcopy(s)
        del bad5["p95_basis"]
        self.assertInvalid(bad5, "experiment_summary")

    def test_repetitions_must_match_run_ids(self):
        s = self._summary()
        s["repetitions"] = len(s["run_ids"]) + 1
        sv.validate(s, "experiment_summary")  # schema alone cannot compare lengths
        with self.assertRaises(sv.SchemaValidationError):
            sv.validate_experiment_summary(s)


class GateReportSchemaTests(SchemaTestCase):
    def _report(self):
        return {
            "experiment_id": "e",
            "generated_at": "2026-12-19T00:00:00Z",
            "harness_git_sha": "0" * 40,
            "status": "warn",
            "summary": {"pass": 1, "warn": 1, "fail": 0},
            "assertions": [
                {"type": "field_present", "config": {"fields": ["hardware"]}, "status": "pass",
                 "observed": {}, "expected": {}, "message": "ok"},
                {"type": "cv_at_most", "config": {"metric": "tpot", "max": 0.05},
                 "status": "warn", "observed": {"cv": 0.1}, "expected": {"cv_at_most": 0.05},
                 "message": "cv above target", "explanation": "Thermal throttling observed."},
            ],
        }

    def test_valid(self):
        sv.validate_gate_report(self._report())
        self.assertEqual(sv.warn_explanations_missing(self._report()), [])

    def test_warn_without_explanation_detected(self):
        r = self._report()
        r["assertions"][1]["explanation"] = "   "
        sv.validate_gate_report(r)  # schema allows null/blank; release check flags it
        self.assertEqual(sv.warn_explanations_missing(r), [1])

    def test_invalid(self):
        r = self._report()
        r["status"] = "ok"
        self.assertInvalid(r, "gate_report")
        r = self._report()
        r["assertions"][0]["type"] = "vibes"
        self.assertInvalid(r, "gate_report")
        r = self._report()
        r["assertions"] = []
        self.assertInvalid(r, "gate_report")


if __name__ == "__main__":
    unittest.main()

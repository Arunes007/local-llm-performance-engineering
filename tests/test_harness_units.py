"""Tests for manifest helpers, config loading, prompt sets, summarizer and roofline estimator."""

from __future__ import annotations

import contextlib
import copy
import io
import itertools
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

from benchmarks import benchmark_runner
from benchmarks import config as config_mod
from benchmarks import gate as gate_mod
from benchmarks import manifest as manifest_mod
from benchmarks import metrics, prompts, schema_validation as sv, telemetry
from benchmarks.adapters.llama_cpp import LlamaCppAdapter
from benchmarks.summarize_runs import load_run_manifests, summarize_experiment
from tests.helpers import make_run_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from tools import roofline_estimator as roof  # noqa: E402


class ManifestTests(unittest.TestCase):
    def _make_freeze_tree(self, tmp: Path):
        model_dir = tmp / "models"
        (model_dir / "tokenizer").mkdir(parents=True)
        gguf = model_dir / "part1.gguf"
        gguf.write_bytes(b"GGUF" + b"x" * 100)
        template = "<|im_start|>user\n{{ x }}<|im_end|>\n"
        tok_cfg = {"chat_template": template}
        (model_dir / "tokenizer" / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg), encoding="utf-8"
        )
        (model_dir / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
        freeze = {
            "primary": {
                "role": "primary",
                "model_id": "Test/Model",
                "model_revision": "rev1",
                "tokenizer_revision": "rev1",
                "default_gguf": {
                    "quant": "Q4_K_M",
                    "quant_method": "gguf",
                    "source_repo": "Test/Model-GGUF",
                    "source_revision": "revg",
                    "conversion": "test conversion",
                    "files": [
                        {
                            "name": "part1.gguf",
                            "size_bytes": gguf.stat().st_size,
                            "sha256": manifest_mod.sha256_file(gguf),
                        }
                    ],
                },
                "tokenizer_files": {
                    "tokenizer_config.json": {
                        "size_bytes": (model_dir / "tokenizer" / "tokenizer_config.json").stat().st_size,
                        "sha256": manifest_mod.sha256_file(model_dir / "tokenizer" / "tokenizer_config.json"),
                    },
                    "tokenizer.json": {
                        "size_bytes": 2,
                        "sha256": manifest_mod.sha256_file(model_dir / "tokenizer" / "tokenizer.json"),
                    },
                },
                "chat_template": {"sha256": manifest_mod.sha256_text(template)},
            }
        }
        return freeze, model_dir, gguf

    def test_verify_model_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            freeze, model_dir, gguf = self._make_freeze_tree(tmp)
            out = manifest_mod.verify_model_artifacts(freeze, model_dir)
            self.assertEqual(out["hashes_checked"], 3)
            self.assertEqual(out["primary_model"]["role"], "primary")
            self.assertEqual(out["primary_model"]["quant"], "Q4_K_M")
            self.assertEqual(out["primary_model"]["quant_source"]["repo"], "Test/Model-GGUF")
            self.assertEqual(out["primary_model"]["quant_source"]["files"][0]["name"], "part1.gguf")
            # Size mismatch
            gguf.write_bytes(b"short")
            with self.assertRaises(manifest_mod.ModelVerificationError):
                manifest_mod.verify_model_artifacts(freeze, model_dir)
            # Same size, different bytes -> hash mismatch
            gguf.write_bytes(b"GGUF" + b"y" * 100)
            with self.assertRaises(manifest_mod.ModelVerificationError):
                manifest_mod.verify_model_artifacts(freeze, model_dir)
            # Hash verification can be disabled for debugging
            manifest_mod.verify_model_artifacts(freeze, model_dir, verify_hashes=False)
            # Template mismatch
            gguf.write_bytes(b"GGUF" + b"x" * 100)
            bad = copy.deepcopy(freeze)
            bad["primary"]["chat_template"]["sha256"] = "0" * 64
            with self.assertRaises(manifest_mod.ModelVerificationError):
                manifest_mod.verify_model_artifacts(bad, model_dir)
            # Missing file
            (model_dir / "tokenizer" / "tokenizer.json").unlink()
            with self.assertRaises(manifest_mod.ModelVerificationError):
                manifest_mod.verify_model_artifacts(freeze, model_dir)

    def test_model_lock_matches_manifest_detects_tampering(self):
        freeze = manifest_mod.load_model_freeze(REPO_ROOT / "model_manifest.json")
        lock = manifest_mod.load_model_lock(REPO_ROOT / "model_lock.yaml")
        manifest_mod.verify_model_lock(lock, freeze)

        def tampered(mutate):
            bad = copy.deepcopy(lock)
            mutate(bad)
            with self.assertRaises(manifest_mod.ModelLockError):
                manifest_mod.verify_model_lock(bad, freeze)

        tampered(lambda b: b["primary"].update(model_revision="0" * 40))
        tampered(lambda b: b["primary"].update(license="MIT"))
        tampered(lambda b: b["primary"]["chat_template"].update(sha256="0" * 64))
        tampered(lambda b: b["primary"]["chat_template"].update(chars=1))
        tampered(lambda b: b["primary"]["tokenizer_files"]["tokenizer.json"].update(size_bytes=1))
        tampered(lambda b: b["primary"]["tokenizer_files"].pop("config.json"))
        tampered(lambda b: b["primary"].pop("tokenizer_files"))
        tampered(lambda b: b["primary"]["artifacts"]["cross_hardware_gguf"].update(source_revision="x"))
        tampered(lambda b: b["primary"]["artifacts"]["cross_hardware_gguf"].update(quant="Q5_K_M"))
        tampered(lambda b: b["primary"]["artifacts"]["cross_hardware_gguf"]["files"][0].update(
            sha256="0" * 64))
        tampered(lambda b: b["primary"]["artifacts"]["cross_hardware_gguf"].pop("files"))
        tampered(lambda b: b["primary"]["artifacts"]["mlx_4bit"]["files"][0].update(
            sha256="0" * 64))
        tampered(lambda b: b["primary"]["artifacts"]["vllm_awq_int4"].update(quant="GPTQ"))
        tampered(lambda b: b.pop("primary"))

    def test_git_state_requires_commit(self):
        if not shutil.which("git"):
            self.skipTest("git not installed")
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            env = dict(os.environ)
            env.update({
                "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
            })
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
            with self.assertRaises(RuntimeError):
                manifest_mod.git_state(repo)
            (repo / "a.txt").write_text("a\n")
            subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True, env=env)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True, env=env)
            st = manifest_mod.git_state(repo)
            self.assertRegex(st["sha"], r"^[0-9a-f]{40}$")
            self.assertFalse(st["dirty"])
            (repo / "a.txt").write_text("b\n")
            self.assertTrue(manifest_mod.git_state(repo)["dirty"])

    def test_json_helpers(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sub" / "x.json"
            manifest_mod.write_json(p, {"a": 1})
            self.assertEqual(manifest_mod.read_json(p), {"a": 1})
            jl = Path(td) / "rows.jsonl"
            manifest_mod.append_jsonl(jl, {"a": 1})
            manifest_mod.append_jsonl(jl, {"a": 2})
            self.assertEqual(manifest_mod.read_jsonl(jl), [{"a": 1}, {"a": 2}])


class ConfigTests(unittest.TestCase):
    def test_load_smoke_and_roofline_configs(self):
        for name in ("h0_smoke", "m1max_qwen7b_q4_roofline", "h1n_rtx4090_qwen7b_q4_roofline"):
            cfg = config_mod.load_experiment_config(
                REPO_ROOT / "benchmarks" / "configs" / f"{name}.yaml", repo_root=REPO_ROOT
            )
            self.assertEqual(cfg["experiment_id"], name)
            self.assertEqual(cfg["adapter"], "llama_cpp")
            self.assertEqual(cfg["runtime"]["config"]["n_gpu_layers"], 99)
            self.assertEqual(cfg["output_root"], "benchmarks/results")
            self.assertEqual(cfg["telemetry"]["device_memory"], "auto")
            self.assertTrue(cfg["assertions"])

    def test_h1n_config_pins_cuda_binary_and_nvidia_gate(self):
        cfg = config_mod.load_experiment_config(
            REPO_ROOT / "benchmarks" / "configs" / "h1n_rtx4090_qwen7b_q4_roofline.yaml",
            repo_root=REPO_ROOT,
        )
        self.assertEqual(cfg["runtime"]["binary"], "/workspace/llama.cpp/build/bin/llama-server")
        # Same workload and sampling as the M1 Max 1.3 experiment (G8 controls).
        m1 = config_mod.load_experiment_config(
            REPO_ROOT / "benchmarks" / "configs" / "m1max_qwen7b_q4_roofline.yaml",
            repo_root=REPO_ROOT,
        )
        self.assertEqual(cfg["workload"], m1["workload"])
        self.assertEqual(cfg["repetitions"], m1["repetitions"])
        field_assertion = [a for a in cfg["assertions"] if "field_present" in a][0]
        self.assertIn("device_memory", field_assertion["field_present"])
        self.assertIn("hardware", field_assertion["field_present"])

    def test_model_dir_env_overrides(self):
        with mock.patch.dict(
            os.environ,
            {
                "LLM_PERF_MODEL_DIR": "/workspace/models",
                "LLM_PERF_MODEL_MANIFEST": "/workspace/model_manifest.json",
                "LLM_PERF_MODEL_LOCK": "/workspace/model_lock.yaml",
            },
            clear=False,
        ):
            cfg = config_mod.load_experiment_config(
                REPO_ROOT / "benchmarks" / "configs" / "m1max_qwen7b_q4_roofline.yaml",
                repo_root=REPO_ROOT,
            )
        self.assertEqual(cfg["model"]["dir"], "/workspace/models")
        self.assertEqual(cfg["model"]["manifest"], "/workspace/model_manifest.json")
        self.assertEqual(cfg["model"]["lock"], "/workspace/model_lock.yaml")

    def test_invalid_configs_rejected(self):
        base = config_mod.load_experiment_config(
            REPO_ROOT / "benchmarks" / "configs" / "h0_smoke.yaml", repo_root=REPO_ROOT
        )
        cases = [
            {"experiment_id": "Bad-ID"},
            {"adapter": "unknown"},
            {"repetitions": 0},
            {"workload": {**base["workload"], "generation_tokens": 1}},
            {"workload": {**base["workload"], "context_length": 64 + 16}},
            {"workload": {**base["workload"], "state": "warm"}},
            {"workload": {**base["workload"], "sampling": {"temperature": 0, "top_p": 2.0, "seed": 0}}},
            {"assertions": []},
            {"model": {"artifact": "other"}},
        ]
        for override in cases:
            cfg = copy.deepcopy(base)
            for k, v in override.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k] = {**cfg[k], **v}
                else:
                    cfg[k] = v
            with self.subTest(override=list(override)):
                with self.assertRaises(config_mod.ConfigError):
                    config_mod.validate_config(cfg, repo_root=REPO_ROOT)

    def test_deep_merge(self):
        merged = config_mod.deep_merge({"a": {"b": 1, "c": 2}, "l": [1, 2]}, {"a": {"c": 3}, "l": [9]})
        self.assertEqual(merged, {"a": {"b": 1, "c": 3}, "l": [9]})


class PromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        model_dir = Path(os.environ.get("LLM_PERF_MODEL_DIR") or (REPO_ROOT / "models"))
        cls.tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"), local_files_only=True)

    def test_prompt_sets_have_exact_tokens(self):
        for name, tokens in (("short_64", 64), ("short_512", 512), ("ctx_2048", 2048), ("ctx_4096", 4096)):
            items = prompts.load_prompt_set(
                REPO_ROOT / "benchmarks" / "prompts" / f"{name}.jsonl", self.tok, expected_tokens=tokens
            )
            self.assertGreaterEqual(len(items), 2)
            for it in items:
                self.assertEqual(it.token_count, tokens)
                self.assertTrue(it.formatted_prompt.endswith("<|im_start|>assistant\n"))

    def test_wrong_expected_tokens_raise(self):
        with self.assertRaises(prompts.PromptError):
            prompts.load_prompt_set(
                REPO_ROOT / "benchmarks" / "prompts" / "short_64.jsonl", self.tok, expected_tokens=65
            )
        with self.assertRaises(prompts.PromptError):
            prompts.load_prompt_set(REPO_ROOT / "benchmarks" / "prompts" / "missing.jsonl", self.tok)


class SummarizeAndGateDirTests(unittest.TestCase):
    def _write_exp(self, exp_dir: Path, runs: list[dict]):
        for r in runs:
            rd = exp_dir / "runs" / r["run_id"]
            rd.mkdir(parents=True, exist_ok=True)
            manifest_mod.write_json(rd / "run_manifest.json", r)
        cfg = {
            "experiment_id": "exp",
            "assertions": [
                {"field_present": ["hardware", "runtime_version"]},
                {"cv_at_most": 0.1, "metric": "tpot", "severity": "warn"},
            ],
        }
        with open(exp_dir / "experiment_config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

    def test_summarize_and_evaluate(self):
        with tempfile.TemporaryDirectory() as td:
            exp_dir = Path(td) / "exp"
            runs = [
                make_run_manifest("exp__run_01", "exp", 0),
                make_run_manifest("exp__run_02", "exp", 1, tpot_p50_ms=21.0, decode_tokens_per_sec=47.6),
            ]
            self._write_exp(exp_dir, runs)
            loaded = load_run_manifests(exp_dir)
            self.assertEqual([r["run_id"] for r in loaded], ["exp__run_01", "exp__run_02"])
            summary = summarize_experiment(exp_dir, write=True)
            self.assertEqual(summary["repetitions"], 2)
            self.assertEqual(summary["run_ids"], ["exp__run_01", "exp__run_02"])
            self.assertAlmostEqual(summary["run_level_statistics"]["tpot_median_ms"], 20.5)
            on_disk = manifest_mod.read_json(exp_dir / "experiment_summary.json")
            self.assertEqual(on_disk["run_ids"], summary["run_ids"])
            report = gate_mod.evaluate_experiment_dir(exp_dir, write=True)
            self.assertEqual(report["status"], "pass")
            sv.validate_gate_report(manifest_mod.read_json(exp_dir / "gate_report.json"))

            # Add a run without refreshing the summary -> stale summary detected.
            extra = make_run_manifest("exp__run_03", "exp", 2, tpot_p50_ms=22.0, decode_tokens_per_sec=45.45)
            rd = exp_dir / "runs" / extra["run_id"]
            rd.mkdir(parents=True)
            manifest_mod.write_json(rd / "run_manifest.json", extra)
            with self.assertRaises(ValueError):
                gate_mod.evaluate_experiment_dir(exp_dir, write=True)

    def test_invalid_manifest_in_runs_dir(self):
        with tempfile.TemporaryDirectory() as td:
            exp_dir = Path(td) / "exp"
            bad = make_run_manifest("exp__run_01", "exp", 0)
            del bad["hardware"]
            self._write_exp(exp_dir, [bad])
            with self.assertRaises(sv.SchemaValidationError):
                load_run_manifests(exp_dir)

    def test_no_runs_raises(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                load_run_manifests(Path(td) / "exp")


class FetchModelToolTests(unittest.TestCase):
    def test_plan_dry_run_and_validity_for_staged_model_dir(self):
        from tools import fetch_model

        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "staged_models"
            tok_dir = model_dir / "tokenizer"
            tok_dir.mkdir(parents=True)
            gguf = model_dir / "part1.gguf"
            gguf.write_bytes(b"GGUF1234")
            tok = tok_dir / "tokenizer.json"
            tok.write_text("{}", encoding="utf-8")
            freeze = {
                "primary": {
                    "model_id": "org/model",
                    "model_revision": "rev1",
                    "default_gguf": {
                        "source_repo": "org/gguf",
                        "source_revision": "rev2",
                        "files": [
                            {
                                "name": "part1.gguf",
                                "size_bytes": 8,
                                "sha256": manifest_mod.sha256_file(gguf),
                            }
                        ],
                    },
                    "tokenizer_files": {
                        "tokenizer.json": {
                            "size_bytes": 2,
                            "sha256": manifest_mod.sha256_file(tok),
                        }
                    },
                }
            }
            manifest = Path(td) / "manifest.json"
            manifest.write_text(json.dumps(freeze), encoding="utf-8")
            plan = fetch_model._artifact_plan(fetch_model._load_manifest(manifest), model_dir)
            self.assertEqual([p["filename"] for p in plan], ["part1.gguf", "tokenizer.json"])
            self.assertEqual(plan[0]["repo"], "org/gguf")
            self.assertEqual(plan[1]["revision"], "rev1")
            self.assertEqual(plan[1]["dest"], tok_dir / "tokenizer.json")
            for item in plan:
                self.assertTrue(fetch_model._is_valid(item, verify_hash=True))
            gguf.write_bytes(b"GGUF9999")
            self.assertFalse(fetch_model._is_valid(plan[0], verify_hash=True))
            self.assertTrue(fetch_model._is_valid(plan[0], verify_hash=False))
            gguf.write_bytes(b"GGUF1234")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = fetch_model.main(
                    ["--model-dir", str(model_dir), "--manifest", str(manifest), "--dry-run"]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().count("valid"), 2)


class NvidiaPathTests(unittest.TestCase):
    def test_linux_nvidia_hardware_capture(self):
        def fake_run(cmd, timeout=15.0):
            if str(cmd[0]).endswith("nvidia-smi") and "--query-gpu=name,memory.total,driver_version" in cmd:
                return "NVIDIA GeForce RTX 4090, 24564, 550.54.15"
            if str(cmd[0]).endswith("nvidia-smi"):
                return (
                    "| NVIDIA-SMI 550.54.15   Driver Version: 550.54.15   CUDA Version: 12.4 |"
                )
            return None

        with mock.patch.object(manifest_mod.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(manifest_mod, "_run_capture", side_effect=fake_run):
            hw = manifest_mod._linux_hardware()
        self.assertEqual(hw["platform"], "nvidia")
        self.assertEqual(hw["gpu_name"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(hw["memory_type"], "vram")
        self.assertEqual(hw["memory_bytes"], 24564 * 1024 * 1024)
        self.assertEqual(hw["driver_version"], "550.54.15")
        self.assertEqual(hw["cuda_version"], "12.4")
        sv.validate(make_run_manifest(hardware=hw), "run_manifest")

    def test_adapter_backend_info_cuda_and_metal(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            log.write_text(
                "load_backend: loaded CUDA backend from libggml-cuda.so\n"
                "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 24564 MiB):\n"
                "  Device 0: NVIDIA GeForce RTX 4090, compute capability 8.9, VMM: yes, VRAM: 24564 MiB\n"
                "load_tensors: offloaded 29/29 layers to GPU\n",
                encoding="utf-8",
            )
            a = LlamaCppAdapter(REPO_ROOT, {}, log_path=log)
            info = a.backend_info()
            self.assertEqual(info["backend"], "cuda")
            self.assertEqual(info["offloaded_layers"], 29)
            self.assertEqual(info["total_layers"], 29)
            self.assertEqual(info["devices"][0]["name"], "NVIDIA GeForce RTX 4090")
            self.assertEqual(info["devices"][0]["compute_capability"], "8.9")
            self.assertEqual(info["devices"][0]["vram_mib"], 24564)
            self.assertIn("backend", a.runtime_config())

            log.write_text(
                "ggml_metal_device_init: GPU name:   MTL0 (Apple M1 Max)\n"
                "load_backend: loaded MTL backend from libggml-metal.so\n"
                "load_tensors: offloaded 29/29 layers to GPU\n",
                encoding="utf-8",
            )
            minfo = a.backend_info()
            self.assertEqual(minfo["backend"], "metal")
            self.assertEqual(minfo["devices"][0]["name"], "MTL0 (Apple M1 Max)")

    def test_read_nvidia_gpu_memory_parses_mib(self):
        fake = subprocess.CompletedProcess(
            ["nvidia-smi"], 0, stdout="0, 24564, 24576\n", stderr=""
        )
        with mock.patch.object(telemetry.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(telemetry.subprocess, "run", return_value=fake):
            dev = telemetry.read_nvidia_gpu_memory()
        self.assertIsNotNone(dev)
        self.assertEqual(dev["used_bytes"], 24564 * 1024 * 1024)
        self.assertEqual(dev["total_bytes"], 24576 * 1024 * 1024)
        self.assertEqual(dev["gpus"][0]["index"], 0)

    def test_sampler_records_device_memory_peak_separately(self):
        seq = itertools.count(start=1)

        def fake_getter():
            i = next(seq)
            return {"gpus": [{"index": 0, "used_bytes": i * 1000, "total_bytes": 2_000_000}],
                    "used_bytes": i * 1000, "total_bytes": 2_000_000}

        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "telemetry.jsonl"
            sampler = telemetry.TelemetrySampler(
                lambda: os.getpid(),
                log,
                interval_s=0.05,
                thermal=False,
                device_memory=True,
                device_memory_interval_s=0.05,
            )
            with mock.patch.object(telemetry, "read_nvidia_gpu_memory", side_effect=fake_getter):
                sampler.start()
                time.sleep(0.28)
                summary = sampler.stop()
            rows = manifest_mod.read_jsonl(log)
        dm = summary["device_memory"]
        self.assertIsNotNone(dm)
        used = [r["device_memory"]["used_bytes"] for r in rows if "device_memory" in r]
        self.assertEqual(dm["samples"], len(used))
        self.assertGreaterEqual(dm["samples"], 2)
        self.assertEqual(dm["peak_used_bytes"], max(used))
        self.assertEqual(dm["first_sample_bytes"], used[0])
        self.assertEqual(dm["scope"], "device")
        self.assertEqual(dm["memory_type"], "vram")
        self.assertEqual(summary["peak_rss_bytes"] > 0, True)


class ContainerImageTests(unittest.TestCase):
    _ENV_KEYS = (
        "container", "KUBERNETES_SERVICE_HOST", "VAST_CONTAINERLABEL", "DOCKER_CONTAINER",
        "LLM_PERF_CONTAINER_IMAGE", "LLM_PERF_CONTAINER_IMAGE_REF",
        "LLM_PERF_CONTAINER_IMAGE_DIGEST",
    )

    def _env(self, **values):
        patched = {k: values.get(k, "") for k in self._ENV_KEYS}
        return mock.patch.dict(os.environ, patched, clear=False)

    def test_non_container_host_reports_not_applicable(self):
        with mock.patch.object(manifest_mod, "_container_detection_sources", return_value=[]), \
                self._env():
            info = manifest_mod.collect_container_image()
        self.assertFalse(info["detected"])
        self.assertFalse(info["digest_required"])
        self.assertFalse(info["digest_resolved"])
        self.assertIsNone(info["image_reference"])
        self.assertIsNone(info["image_digest"])
        self.assertEqual(info["detection_sources"], [])

    def test_container_without_digest_fails_fast(self):
        tag_only = "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04"
        with mock.patch.object(manifest_mod, "_container_detection_sources", return_value=["/.dockerenv"]), \
                self._env(LLM_PERF_CONTAINER_IMAGE=tag_only):
            with self.assertRaises(RuntimeError) as ctx:
                manifest_mod.collect_container_image()
        self.assertIn("sha256", str(ctx.exception))
        self.assertIn("docker inspect", str(ctx.exception))
        with mock.patch.object(manifest_mod, "_container_detection_sources", return_value=["/.dockerenv"]), \
                self._env():
            with self.assertRaises(RuntimeError):
                manifest_mod.collect_container_image()
        with mock.patch.object(manifest_mod, "_container_detection_sources", return_value=["/.dockerenv"]), \
                self._env(LLM_PERF_CONTAINER_IMAGE=tag_only, LLM_PERF_CONTAINER_IMAGE_DIGEST="sha256:short"):
            with self.assertRaises(RuntimeError):
                manifest_mod.collect_container_image()

    def test_container_with_resolved_digest_is_recorded(self):
        digest = "sha256:" + "a" * 64
        ref = "vastai/base-image:cuda-12.8.1-auto"
        with mock.patch.object(manifest_mod, "_container_detection_sources", return_value=["/.dockerenv"]), \
                self._env(LLM_PERF_CONTAINER_IMAGE=f"{ref}@{digest}"):
            info = manifest_mod.collect_container_image()
        self.assertTrue(info["detected"])
        self.assertTrue(info["digest_required"])
        self.assertTrue(info["digest_resolved"])
        self.assertEqual(info["image_reference"], ref)
        self.assertEqual(info["image_digest"], digest)
        self.assertEqual(info["detection_sources"], ["/.dockerenv"])

    def test_separate_ref_and_digest_env(self):
        digest = "sha256:" + "b" * 64
        ref = "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04"
        with mock.patch.object(manifest_mod, "_container_detection_sources", return_value=["/.dockerenv"]), \
                self._env(LLM_PERF_CONTAINER_IMAGE_REF=ref, LLM_PERF_CONTAINER_IMAGE_DIGEST=digest):
            info = manifest_mod.collect_container_image()
        self.assertTrue(info["digest_resolved"])
        self.assertEqual(info["image_reference"], ref)
        self.assertEqual(info["image_digest"], digest)

    def test_environment_record_includes_container_block(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            exp = tmp / "exp"
            exp.mkdir()
            lock_path = tmp / "model_lock.yaml"
            lock_path.write_text("primary: {}\n", encoding="utf-8")
            cfg = {
                "experiment_id": "e",
                "runtime": {"name": "llama.cpp", "binary": "llama-server"},
                "adapter": "llama_cpp",
                "model": {"manifest": "model_manifest.json"},
            }
            verification = {
                "hashes_checked": 2,
                "model_path": "models/a.gguf",
                "gguf_paths": ["models/a.gguf"],
            }
            container = {
                "detected": True,
                "detection_sources": ["/.dockerenv"],
                "image_reference": "nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04",
                "image_digest": "sha256:" + "c" * 64,
                "digest_required": True,
                "digest_resolved": True,
            }
            with mock.patch.object(benchmark_runner, "_runtime_version_probe", return_value={"version": "x"}):
                benchmark_runner._write_environment_record(
                    exp,
                    cfg_path=tmp / "cfg.yaml",
                    cfg=cfg,
                    freeze={"frozen_at": "2026-12-19"},
                    git_state={"sha": "0" * 40, "dirty": False},
                    hardware={"platform": "nvidia"},
                    container=container,
                    verification=verification,
                    lock={"frozen_at": "2026-12-19", "status": "frozen", "machine_record": "model_manifest.json"},
                    lock_path=lock_path,
                    tokenizer_dir=tmp / "tokenizer",
                    command=["python3", "benchmarks/benchmark_runner.py"],
                )
            record = json.loads((exp / "environment.json").read_text(encoding="utf-8"))
        self.assertEqual(record["container"], container)


class EstimatorTests(unittest.TestCase):
    def test_tensor_profile_matches_frozen_manifest(self):
        from tools import derive_gguf_tensor_profile as profile_mod
        profile = json.loads((REPO_ROOT / "gguf_tensor_profile.json").read_text(encoding="utf-8"))
        traffic = profile_mod.validate_profile(profile, REPO_ROOT / "model_manifest.json")
        totals = profile["totals"]
        self.assertEqual(totals["tensor_count"], 339)
        self.assertEqual(totals["tensor_data_bytes"], 4_677_120_000)
        self.assertEqual(totals["gguf_file_bytes"], 4_683_073_632)
        self.assertEqual(totals["non_tensor_overhead_bytes"], 5_953_632)
        self.assertEqual(traffic["embedding_tensor"], "token_embd.weight")
        self.assertEqual(traffic["embedding_row_bytes"], 2_016)
        self.assertEqual(traffic["embedding_full_tensor_bytes"], 306_561_024)
        self.assertEqual(traffic["output_tensor"], "output.weight")
        self.assertEqual(traffic["output_full_tensor_bytes"], 447_068_160)
        self.assertEqual(traffic["weight_bytes_per_token"], 4_370_560_992)
        self.assertAlmostEqual(traffic["output_share_of_weight_traffic"], 0.1022907953506029, places=12)
        self.assertAlmostEqual(
            traffic["embedding_row_share_of_weight_traffic"], 4.612680165521415e-07, places=18
        )
        emb = next(t for t in profile["tensors"] if t["name"] == "token_embd.weight")
        out = next(t for t in profile["tensors"] if t["name"] == "output.weight")
        self.assertEqual(emb["bytes"], 306_561_024)
        self.assertEqual(out["bytes"], 447_068_160)
        self.assertEqual(
            traffic["weight_bytes_per_token"],
            totals["tensor_data_bytes"] - emb["bytes"] + 2_016,
        )

    def test_rejects_tampered_tensor_profile(self):
        from tools import derive_gguf_tensor_profile as profile_mod
        profile = json.loads((REPO_ROOT / "gguf_tensor_profile.json").read_text(encoding="utf-8"))
        mutations = (
            lambda p: p["decode_weight_traffic"].update(weight_bytes_per_token=1),
            lambda p: p["decode_weight_traffic"].update(output_full_tensor_bytes=0),
            lambda p: p["totals"].update(tensor_data_bytes=1),
            lambda p: p["manifest"].update(sha256="0" * 64),
            lambda p: p["model"].update(model_revision="0" * 40),
        )
        for mutate in mutations:
            bad = copy.deepcopy(profile)
            mutate(bad)
            with self.subTest(mutation=mutations.index(mutate)):
                with self.assertRaises(ValueError):
                    profile_mod.validate_profile(bad, REPO_ROOT / "model_manifest.json")
        tampered = copy.deepcopy(profile)
        tampered["decode_weight_traffic"]["weight_bytes_per_token"] = 1
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "profile.json"
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                roof.load_model_facts(REPO_ROOT / "model_manifest.json", path)

    def test_derive_profile_from_synthetic_gguf(self):
        from tools import derive_gguf_tensor_profile as profile_mod

        def _s(text):
            b = text.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        def _tensor(name, dims, ggml_type, offset):
            return (
                _s(name)
                + struct.pack("<I", len(dims))
                + struct.pack(f"<{len(dims)}Q", *dims)
                + struct.pack("<IQ", ggml_type, offset)
            )

        header = b"GGUF" + struct.pack("<IQQ", 3, 3, 1)
        header += _s("general.alignment") + struct.pack("<II", 4, 32)
        header += _tensor("token_embd.weight", [256, 2], 12, 0)  # Q4_K: 288 B
        header += _tensor("output.weight", [4, 2], 0, 288)  # F32: 32 B
        header += _tensor("output_norm.weight", [4], 0, 320)  # F32: 16 B
        data_start = ((len(header) + 31) // 32) * 32
        gguf = header + b"\0" * (data_start - len(header)) + b"\0" * 336
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / "models"
            model_dir.mkdir()
            (model_dir / "part.gguf").write_bytes(gguf)
            manifest = {
                "primary": {
                    "model_id": "Test/Model",
                    "model_revision": "rev1",
                    "architecture": "Qwen2ForCausalLM",
                    "default_gguf": {
                        "quant": "Q4_K_M",
                        "quant_method": "gguf",
                        "source_repo": "Test/Model-GGUF",
                        "source_revision": "revg",
                        "files": [{
                            "name": "part.gguf",
                            "size_bytes": len(gguf),
                            "sha256": manifest_mod.sha256_file(model_dir / "part.gguf"),
                        }],
                        "total_size_bytes": len(gguf),
                    },
                }
            }
            manifest_path = tmp / "model_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            profile = profile_mod.derive_profile(manifest_path, model_dir)
            self.assertEqual(profile["totals"]["tensor_count"], 3)
            self.assertEqual(profile["totals"]["tensor_data_bytes"], 336)
            self.assertEqual(profile["totals"]["gguf_file_bytes"], len(gguf))
            traffic = profile_mod.validate_profile(profile, manifest_path)
            self.assertEqual(traffic["embedding_row_bytes"], 144)
            self.assertEqual(traffic["embedding_full_tensor_bytes"], 288)
            self.assertEqual(traffic["output_full_tensor_bytes"], 32)
            self.assertEqual(traffic["weight_bytes_per_token"], 336 - 288 + 144)
            self.assertAlmostEqual(traffic["output_share_of_weight_traffic"], 32 / 192)
            self.assertAlmostEqual(traffic["embedding_row_share_of_weight_traffic"], 144 / 192)

    def test_frozen_model_facts_and_estimate(self):
        facts = roof.load_model_facts(REPO_ROOT / "model_manifest.json")
        self.assertEqual(facts["weight_bytes_per_token"], 4_370_560_992)
        self.assertEqual(facts["gguf_file_bytes"], 4_683_073_632)
        self.assertEqual(facts["tensor_data_bytes"], 4_677_120_000)
        self.assertEqual(facts["non_tensor_overhead_bytes"], 5_953_632)
        self.assertEqual(facts["tensor_profile"]["tensor_count"], 339)
        self.assertEqual(facts["tensor_profile"]["embedding_row_bytes"], 2_016)
        self.assertEqual(facts["tensor_profile"]["output_full_tensor_bytes"], 447_068_160)
        self.assertEqual(facts["num_layers"], 28)
        self.assertEqual(facts["num_kv_heads"], 4)
        res = roof.estimate(
            facts,
            memory_bandwidth_gbps=400,
            effective_bandwidth_fraction=1.0,
            context_length=512,
            prompt_tokens=512,
            peak_fp16_tflops=10.4,
            effective_compute_fraction=1.0,
        )
        self.assertEqual(res["kv_cache"]["kv_bytes_per_token"], 57344)
        expected = 400e9 / (4_370_560_992 + 57344 * 512)
        self.assertAlmostEqual(res["decode_batch1"]["theoretical_tokens_per_sec"], expected, places=6)
        self.assertAlmostEqual(expected, 90.9, places=1)
        d = res["decode_batch1"]
        self.assertEqual(d["bytes_read_per_token"], 4_399_921_120)
        self.assertAlmostEqual(d["kv_share_of_bytes_read"], 29_360_128 / 4_399_921_120, places=12)
        self.assertAlmostEqual(d["output_projection_share_of_weight_traffic"], 0.1022907953506029, places=12)
        self.assertAlmostEqual(d["embedding_row_share_of_weight_traffic"], 4.612680165521415e-07, places=18)
        self.assertEqual([b["batch_size"] for b in res["batch_scaling_batch1_decode_roofline"]], [1, 2, 4, 8])
        self.assertGreater(
            res["batch_scaling_batch1_decode_roofline"][3]["throughput_tokens_per_sec"],
            res["batch_scaling_batch1_decode_roofline"][0]["throughput_tokens_per_sec"],
        )
        self.assertIn("prefill", res)
        self.assertGreater(res["prefill"]["ideal_tokens_per_sec"], 0)
        self.assertTrue(
            any("not a bandwidth-utilization or memory-efficiency measurement" in c for c in res["caveats"])
        )

        def _rate(bw):
            return roof.estimate(
                facts, memory_bandwidth_gbps=bw, effective_bandwidth_fraction=1.0,
                context_length=512, prompt_tokens=512, peak_fp16_tflops=None,
                effective_compute_fraction=1.0,
            )["decode_batch1"]["theoretical_tokens_per_sec"]

        self.assertAlmostEqual(_rate(1008), 229.09501613974388, places=9)
        self.assertAlmostEqual(_rate(877.7), 199.4808488748544, places=9)
        # Effective bandwidth fraction scales the decode estimate linearly.
        res2 = roof.estimate(
            facts, memory_bandwidth_gbps=400, effective_bandwidth_fraction=0.7,
            context_length=512, prompt_tokens=512, peak_fp16_tflops=None,
            effective_compute_fraction=1.0,
        )
        self.assertAlmostEqual(res2["decode_batch1"]["theoretical_tokens_per_sec"], expected * 0.7, places=6)
        self.assertNotIn("prefill", res2)

    def test_rejects_bad_inputs(self):
        facts = roof.load_model_facts(REPO_ROOT / "model_manifest.json")
        with self.assertRaises(ValueError):
            roof.estimate(facts, memory_bandwidth_gbps=0, effective_bandwidth_fraction=1.0,
                          context_length=512, prompt_tokens=512, peak_fp16_tflops=None,
                          effective_compute_fraction=1.0)
        with self.assertRaises(ValueError):
            roof.estimate(facts, memory_bandwidth_gbps=400, effective_bandwidth_fraction=1.5,
                          context_length=512, prompt_tokens=512, peak_fp16_tflops=None,
                          effective_compute_fraction=1.0)


if __name__ == "__main__":
    unittest.main()

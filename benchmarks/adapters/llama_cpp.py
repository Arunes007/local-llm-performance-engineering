"""llama.cpp adapter — manages a local llama-server and measures streaming requests.

Design notes
------------
* Uses llama-server's native ``POST /completion`` endpoint with a pre-rendered
  chat prompt (the harness applies the pinned chat template itself, so the
  runtime never silently applies a different template). This keeps the
  chat-template hash exact under G8 and gives token IDs per SSE event
  (``tokens`` array), which yields exact per-chunk token counts.
* ``cache_prompt`` defaults to false so every measured request evaluates its
  full prompt (prompt-reuse experiments turn it on explicitly).
* ``ignore_eos`` defaults to true so each request generates the requested
  number of tokens, making per-request TPOT comparable across workloads. This
  is recorded in runtime_config.
* The client opens a fresh connection per request and measures connection
  setup separately (excluded from TTFT, per G9). TTFT is dispatch -> arrival
  of the first content-bearing event. TPOT is (t_last - t_first)/(N-1) over
  the content-bearing events; when a single event carries all tokens there are
  no intervals and TPOT is reported N/A (None) with timing_granularity
  ``client_chunk_approximation``.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from benchmarks import metrics
from benchmarks.adapters.base import AdapterError, InferenceAdapter, RequestResult, RequestSpec


class LlamaCppAdapter(InferenceAdapter):
    name = "llama.cpp"

    def __init__(
        self,
        repo_root: str | os.PathLike[str],
        runtime_block: dict[str, Any],
        *,
        log_path: str | os.PathLike[str],
        tokenizer: Any | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.runtime_block = dict(runtime_block or {})
        self.cfg = dict(self.runtime_block.get("config") or {})
        self.binary = str(self.runtime_block.get("binary") or "llama-server")
        self.log_path = Path(log_path)
        self.tokenizer = tokenizer
        self.host = str(self.cfg.get("host", "127.0.0.1"))
        self.port: int | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._log_fh: Any | None = None
        self._version: str | None = None
        self._command: list[str] = []
        self._request_defaults: dict[str, Any] = {
            "n_predict": "<workload.generation_tokens>",
            "sampling": "<workload.sampling; merged per request>",
            "stream": True,
            "cache_prompt": bool(self.cfg.get("cache_prompt", False)),
            "ignore_eos": bool(self.cfg.get("ignore_eos", True)),
            "n_keep": 0,
            "return_tokens": True,
        }
        self._startup_timeout_s = float(self.cfg.get("startup_timeout_s", 240))
        self._request_timeout_s = float(self.cfg.get("request_timeout_s", 600))
        self._ignore_eos = bool(self.cfg.get("ignore_eos", True))
        self._cache_prompt = bool(self.cfg.get("cache_prompt", False))
        self._prompt_token_checks: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------ start/stop
    def _build_command(self, model_path: str, context_length: int, seed: int) -> list[str]:
        c = self.cfg
        cmd: list[str] = [
            self.binary,
            "-m",
            model_path,
            "-c",
            str(int(context_length)),
            "-ngl",
            str(c.get("n_gpu_layers", 99)),
            "-t",
            str(c.get("threads", 6)),
            "-tb",
            str(c.get("threads_batch", c.get("threads", 6))),
            "-b",
            str(c.get("batch_size", 2048)),
            "-ub",
            str(c.get("ubatch_size", 512)),
            "-fa",
            str(c.get("flash_attn", "auto")),
            "-np",
            str(c.get("parallel", 1)),
            "--seed",
            str(int(seed)),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        if c.get("no_webui", True) and self._supports_flag("--no-webui"):
            cmd.append("--no-webui")
        if c.get("no_mmap", False):
            cmd.append("--no-mmap")
        if c.get("mlock", False):
            cmd.append("--mlock")
        if c.get("no_warmup", False) and self._supports_flag("--no-warmup"):
            cmd.append("--no-warmup")
        if c.get("metrics", False):
            cmd.append("--metrics")
        for extra in c.get("extra_args") or []:
            cmd.append(str(extra))
        return cmd

    def _supports_flag(self, flag: str) -> bool:
        if not hasattr(self, "_help_cache"):
            try:
                out = subprocess.run(
                    [self.binary, "--help"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                out = ""
            self._help_cache = out
        return flag in self._help_cache

    def _tail_log(self, max_chars: int = 4000) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-max_chars:]

    def start(self, model_paths: list[str], context_length: int, seed: int) -> None:
        if self._process is not None:
            raise AdapterError("adapter already started")
        if not model_paths:
            raise AdapterError("no model path provided")
        self.port = int(self.cfg.get("port") or 0) or _find_free_port(self.host)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._command = self._build_command(model_paths[0], context_length, seed)
        self._log_fh = open(self.log_path, "wb")
        env = dict(os.environ)
        env.setdefault("NO_COLOR", "1")
        try:
            self._process = subprocess.Popen(
                self._command,
                stdin=subprocess.DEVNULL,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                cwd=str(self.repo_root),
                env=env,
                start_new_session=True,
            )
        except OSError as exc:
            self._log_fh.close()
            self._log_fh = None
            raise AdapterError(f"failed to launch {self.binary}: {exc}") from exc

        deadline = time.monotonic() + self._startup_timeout_s
        last_status: str = "no response"
        while time.monotonic() < deadline:
            rc = self._process.poll()
            if rc is not None:
                tail = self._tail_log()
                raise AdapterError(
                    f"llama-server exited during startup (code {rc}).\n--- server.log tail ---\n{tail}"
                )
            try:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=2.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = resp.read()
                last_status = f"HTTP {resp.status}"
                conn.close()
                if resp.status == 200:
                    try:
                        parsed = json.loads(body.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        parsed = {}
                    if parsed.get("status") in (None, "ok"):
                        break
            except (OSError, http.client.HTTPException) as exc:
                last_status = f"{type(exc).__name__}: {exc}"
            time.sleep(0.2)
        else:
            tail = self._tail_log()
            self.stop()
            raise AdapterError(
                f"llama-server not ready after {self._startup_timeout_s}s (last: {last_status}).\n"
                f"--- server.log tail ---\n{tail}"
            )

        self._version = self._detect_version()

    def stop(self) -> None:
        proc = self._process
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
            self._process = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None

    def __enter__(self) -> "LlamaCppAdapter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------ metadata
    @property
    def server_pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def _probe_version(self) -> str | None:
        """Run `binary --version` only when the server log has no version line."""
        try:
            proc = subprocess.run(
                [self.binary, "--version"],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except (OSError, subprocess.SubprocessError):
            return None
        for line in out.splitlines():
            if line.lower().startswith("version:"):
                return line.split(":", 1)[1].strip()
        return None

    def _detect_version(self) -> str:
        # llama-server logs its build line at startup; wait briefly for flush.
        for _ in range(20):
            try:
                text = self.log_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            for line in text.splitlines():
                low = line.strip().lower()
                if low.startswith("version:"):
                    return line.split(":", 1)[1].strip()
            time.sleep(0.05)
        probed = self._probe_version()
        return probed or "llama.cpp (version line not reported)"

    def runtime_version(self) -> str:
        if not self._version:
            raise AdapterError("runtime_version requested before start()")
        return self._version

    def backend_info(self) -> dict[str, Any]:
        """Summarize accelerator init/offload evidence from server.log.

        Distinguishes a CUDA build (NVIDIA, H1n) from a Metal build (Apple
        Silicon, H0a) and records the device names and layer offload counts
        that the runtime itself logged. Purely descriptive: it never changes
        the requested flags.
        """
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        evidence: list[str] = []
        load_backend_lines: list[str] = []
        cuda_devices: list[dict[str, Any]] = []
        metal_device: str | None = None
        offloaded_layers: int | None = None
        total_layers: int | None = None
        cuda_device_count: int | None = None
        cuda_total_vram_mib: int | None = None
        for raw in text.splitlines():
            line = raw.strip()
            low = line.lower()
            relevant = (
                "ggml_cuda" in low
                or "ggml_metal" in low
                or "load_backend: loaded" in low
                or "layers to gpu" in low
                or ("cuda devices" in low and "found" in low)
            )
            if relevant and len(evidence) < 30:
                evidence.append(line[:300])
            if "load_backend: loaded" in low:
                load_backend_lines.append(line[:200])
            m = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", line)
            if m:
                offloaded_layers = int(m.group(1))
                total_layers = int(m.group(2))
            m = re.search(
                r"ggml_cuda_init:\s*found\s+(\d+)\s+CUDA devices\s*\(Total VRAM:\s*(\d+)\s*MiB\)",
                line,
            )
            if m:
                cuda_device_count = int(m.group(1))
                cuda_total_vram_mib = int(m.group(2))
            m = re.search(
                r"Device\s+(\d+):\s*([^,]+),\s*compute capability\s+(\d+\.\d+),\s*VMM:\s*(\w+),\s*VRAM:\s*(\d+)\s*MiB",
                line,
            )
            if m:
                cuda_devices.append(
                    {
                        "id": int(m.group(1)),
                        "name": m.group(2).strip(),
                        "compute_capability": m.group(3),
                        "vmm": m.group(4),
                        "vram_mib": int(m.group(5)),
                    }
                )
            m = re.search(r"ggml_metal_device_init:\s*GPU name:\s*(.+?)\s*$", line)
            if m:
                metal_device = m.group(1).strip()

        if cuda_devices or cuda_device_count is not None or any("ggml_cuda_init" in l for l in evidence):
            backend = "cuda"
        elif metal_device or any("ggml_metal" in l for l in evidence):
            backend = "metal"
        elif load_backend_lines:
            backend = "cpu" if all("CPU" in l or "BLAS" in l for l in load_backend_lines) else "unknown"
        else:
            backend = "unknown"

        devices: list[dict[str, Any]] = list(cuda_devices)
        if not devices and metal_device:
            devices = [{"id": 0, "name": metal_device}]
        info: dict[str, Any] = {
            "backend": backend,
            "offloaded_layers": offloaded_layers,
            "total_layers": total_layers,
            "devices": devices,
            "evidence_lines": evidence,
        }
        if cuda_device_count is not None:
            info["cuda_device_count"] = cuda_device_count
        if cuda_total_vram_mib is not None:
            info["cuda_total_vram_mib"] = cuda_total_vram_mib
        return info

    def runtime_config(self) -> dict[str, Any]:
        return {
            "adapter": "llama_cpp",
            "binary": self.binary,
            "command": self._command,
            "endpoint": "/completion",
            "transport": "http_sse_streaming",
            "connection_per_request": True,
            "ignore_eos": self._ignore_eos,
            "cache_prompt": self._cache_prompt,
            "request_defaults": self._request_defaults,
            "prompt_token_checks": self._prompt_token_checks,
            "backend": self.backend_info(),
        }

    # ------------------------------------------------------------------ helper HTTP
    def tokenize(self, text: str) -> list[int] | None:
        if self.port is None:
            return None
        body = json.dumps(
            {"content": text, "add_special": False, "parse_special": True}
        ).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=60)
        try:
            conn.request(
                "POST",
                "/tokenize",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            data = resp.read()
            if resp.status != 200:
                return None
            obj = json.loads(data.decode("utf-8", errors="replace"))
            toks = obj.get("tokens") or []
            return [int(t["id"]) if isinstance(t, dict) else int(t) for t in toks]
        except (OSError, http.client.HTTPException, ValueError):
            return None
        finally:
            conn.close()

    def check_prompt_tokens(self, prompt_id: str, prompt: str, expected: int) -> dict[str, Any]:
        """Cross-check pinned-tokenizer prompt count against runtime /tokenize."""
        runtime_ids = self.tokenize(prompt)
        result: dict[str, Any] = {
            "expected_pinned_tokenizer": int(expected),
            "runtime_tokens": None if runtime_ids is None else len(runtime_ids),
            "match": runtime_ids is not None and len(runtime_ids) == int(expected),
        }
        self._prompt_token_checks[prompt_id] = result
        return result

    # ------------------------------------------------------------------ generate
    def generate(self, spec: RequestSpec) -> RequestResult:
        if self.port is None or self._process is None:
            raise AdapterError("generate() called before start()")
        sampling = spec.sampling
        payload: dict[str, Any] = {
            "prompt": spec.prompt,
            "n_predict": int(spec.max_tokens),
            "temperature": float(sampling.get("temperature", 0.0)),
            "top_p": float(sampling.get("top_p", 1.0)),
            "top_k": int(sampling.get("top_k", 40)),
            "min_p": float(sampling.get("min_p", 0.0)),
            "repeat_penalty": float(sampling.get("repeat_penalty", 1.0)),
            "presence_penalty": float(sampling.get("presence_penalty", 0.0)),
            "frequency_penalty": float(sampling.get("frequency_penalty", 0.0)),
            "seed": int(sampling.get("seed", 0)),
            "stream": True,
            "cache_prompt": self._cache_prompt,
            "ignore_eos": self._ignore_eos,
            "n_keep": 0,
            "return_tokens": True,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        res = RequestResult(
            request_id=spec.request_id,
            prompt_id=spec.prompt_id,
            ok=False,
        )
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self._request_timeout_s)
        try:
            t_conn0 = time.monotonic_ns()
            conn.connect()
            t_connected = time.monotonic_ns()
            res.connected_ns = t_connected
            res.connection_setup_ms = (t_connected - t_conn0) / 1_000_000.0

            t_send = time.monotonic_ns()
            res.send_ns = t_send
            conn.request("POST", "/completion", body=body, headers=headers)
            resp = conn.getresponse()
            res.http_status = resp.status
            if resp.status != 200:
                err_body = resp.read(2000).decode("utf-8", errors="replace")
                res.error = f"HTTP {resp.status}: {err_body}"
                res.finish_ns = time.monotonic_ns()
                return res

            output_parts: list[str] = []
            chunk_tokens: list[int] = []
            chunk_arrivals: list[int] = []
            server_timings: dict[str, Any] | None = None
            stop_type: str | None = None
            saw_stop = False
            tokens_evaluated: int | None = None
            raw_events = 0
            stream_error: str | None = None
            used_text_fallback = False

            while True:
                line = resp.readline()
                t_line = time.monotonic_ns()
                if not line:
                    break
                try:
                    text = line.decode("utf-8", errors="replace").strip()
                except Exception:  # noqa: BLE001
                    continue
                if not text:
                    continue
                if not text.startswith("data:"):
                    # Ignore SSE comments / event names / keepalives.
                    continue
                data_str = text[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                raw_events += 1
                if "error" in obj and obj.get("error"):
                    err = obj["error"]
                    stream_error = f"server error: {err}"
                    break
                if isinstance(obj.get("timings"), dict):
                    server_timings = obj["timings"]
                if obj.get("tokens_evaluated") is not None:
                    try:
                        tokens_evaluated = int(obj["tokens_evaluated"])
                    except (TypeError, ValueError):
                        pass
                if obj.get("stop_type"):
                    stop_type = str(obj["stop_type"])
                tokens = obj.get("tokens") or []
                content = obj.get("content")
                if content is None:
                    content = ""
                is_content = bool(content) or bool(tokens)
                if is_content:
                    n_tok = len(tokens)
                    if n_tok == 0 and content:
                        # Fallback when a runtime/version omits token IDs: count
                        # the chunk text with the pinned tokenizer and record it.
                        used_text_fallback = True
                        if self.tokenizer is not None:
                            n_tok = len(self.tokenizer.encode(content).ids)
                        else:
                            n_tok = 1
                    chunk_arrivals.append(t_line)
                    chunk_tokens.append(int(n_tok))
                    if content:
                        output_parts.append(content)
                if obj.get("stop") is True:
                    saw_stop = True

            res.finish_ns = time.monotonic_ns()
            res.raw_event_count = raw_events
            res.output_text = "".join(output_parts)
            res.chunk_arrival_ns = chunk_arrivals
            res.chunk_token_counts = chunk_tokens
            res.content_chunks = len(chunk_arrivals)
            res.output_tokens = sum(chunk_tokens) if chunk_tokens else None
            res.server_timings = server_timings
            res.finish_reason = stop_type or ("stop" if saw_stop else "stream_end")
            res.timing_granularity = metrics.granularity_from_chunks(chunk_tokens)
            res.token_counting = "pinned_tokenizer" if used_text_fallback else "runtime_usage"
            res.runtime_prompt_tokens = tokens_evaluated
            if server_timings and res.runtime_prompt_tokens is None:
                pn = server_timings.get("prompt_n")
                if pn is not None:
                    try:
                        res.runtime_prompt_tokens = int(pn)
                    except (TypeError, ValueError):
                        pass
            if chunk_arrivals:
                res.first_token_ns = chunk_arrivals[0]
                res.last_token_ns = chunk_arrivals[-1]
            if stream_error:
                res.error = stream_error
                res.ok = False
                return res
            if not chunk_arrivals or not res.output_tokens:
                res.error = (
                    f"no content-bearing chunks parsed (raw_events={raw_events}, "
                    f"stop={saw_stop}); server.log tail: {self._tail_log(500)}"
                )
                res.ok = False
                return res
            res.output_sha256 = hashlib.sha256(res.output_text.encode("utf-8")).hexdigest()
            res.ok = True
            return res
        except (OSError, http.client.HTTPException, ValueError) as exc:
            res.error = f"{type(exc).__name__}: {exc}"
            res.finish_ns = time.monotonic_ns()
            res.ok = False
            return res
        finally:
            try:
                conn.close()
            except OSError:
                pass


def _find_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])

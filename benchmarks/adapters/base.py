"""Shared adapter interface.

The current release implements LlamaCppAdapter. Other runtimes can be added
as further adapters without changing the runner: adapters implement this
interface and return RequestResult objects with the same required fields.

A RequestResult carries client-observed timestamps from a monotonic clock in
nanoseconds plus token counts per content-bearing streaming chunk so the
runner can derive TTFT, TPOT and timing_granularity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RequestSpec:
    """One generation request sent by the workload."""

    request_id: str
    prompt_id: str
    prompt: str
    expected_prompt_tokens: int
    max_tokens: int
    sampling: dict[str, Any]


@dataclass
class RequestResult:
    """Observation of one request. Timestamps are time.monotonic_ns values."""

    request_id: str
    prompt_id: str
    ok: bool
    error: str | None = None
    shell: str | None = None
    http_status: int | None = None
    send_ns: int | None = None
    connected_ns: int | None = None
    first_token_ns: int | None = None
    last_token_ns: int | None = None
    finish_ns: int | None = None
    output_text: str = ""
    content_chunks: int = 0
    chunk_token_counts: list[int] = field(default_factory=list)
    chunk_arrival_ns: list[int] = field(default_factory=list)
    output_tokens: int | None = None
    runtime_prompt_tokens: int | None = None
    timing_granularity: str | None = None
    token_counting: str = "runtime_usage"
    finish_reason: str | None = None
    output_sha256: str | None = None
    server_timings: dict[str, Any] | None = None
    raw_event_count: int = 0
    connection_setup_ms: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AdapterError(RuntimeError):
    """Adapter failed to start or execute."""


class InferenceAdapter(ABC):
    """Contract every runtime adapter implements (G6)."""

    name: str = "base"

    @abstractmethod
    def start(self, model_paths: list[str], context_length: int, seed: int) -> None:
        """Start the runtime (or server subprocess) and wait until ready."""

    @abstractmethod
    def generate(self, spec: RequestSpec) -> RequestResult:
        """Send one streaming request and return client-observed timings."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the runtime/server and release resources (idempotent)."""

    @property
    @abstractmethod
    def server_pid(self) -> int | None:
        """PID of the server process for telemetry, or None when not running."""

    @abstractmethod
    def runtime_version(self) -> str:
        """Pinned runtime version/build string reported by the runtime."""

    @abstractmethod
    def runtime_config(self) -> dict[str, Any]:
        """Resolved adapter-specific configuration recorded in run_manifest."""

    def tokenize(self, text: str) -> list[int] | None:
        """Runtime-side tokenization cross-check; adapters may return None."""
        return None

    def peak_memory(self) -> dict[str, Any] | None:
        """Optional device-scope memory measurement (e.g. VRAM).

        Process-scope RSS/unified-memory peaks are collected by the telemetry
        sampler. Adapters that can measure device-level usage (NVIDIA VRAM)
        return a peak_memory record; otherwise None.
        """
        return None

"""Prompt-set loading and chat-template rendering with the pinned tokenizer.

Prompts are stored as JSONL rows of chat messages. The harness renders them
with the frozen chat template (hash checked against model_manifest.json) and
counts tokens with the pinned tokenizer revision. Runtime-side /tokenize is
cross-checked by the adapter when available.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class PromptError(ValueError):
    """Raised when a prompt set cannot be loaded or violates the contract."""


@dataclass(frozen=True)
class PromptItem:
    prompt_id: str
    messages: list[dict[str, Any]]
    formatted_prompt: str
    token_count: int


def load_prompt_set(
    path: str | Path,
    tokenizer: Any,
    *,
    expected_tokens: int | None = None,
) -> list[PromptItem]:
    """Read a JSONL prompt set, render with the pinned chat template, count tokens."""
    p = Path(path)
    if not p.is_file():
        raise PromptError(f"prompt set not found: {p}")
    items: list[PromptItem] = []
    seen_ids: set[str] = set()
    with open(p, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PromptError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            pid = row.get("prompt_id")
            messages = row.get("messages")
            if not isinstance(pid, str) or not pid:
                raise PromptError(f"{p}:{lineno}: prompt_id is required")
            if pid in seen_ids:
                raise PromptError(f"{p}:{lineno}: duplicate prompt_id {pid!r}")
            seen_ids.add(pid)
            if not isinstance(messages, list) or not messages:
                raise PromptError(f"{p}:{lineno}: messages must be a non-empty list")
            for m in messages:
                if not isinstance(m, dict) or "role" not in m or "content" not in m:
                    raise PromptError(f"{p}:{lineno}: each message needs role and content")
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception as exc:  # noqa: BLE001
                raise PromptError(f"{p}:{lineno}: chat template rendering failed: {exc}") from exc
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            count = len(ids)
            if expected_tokens is not None and count != expected_tokens:
                raise PromptError(
                    f"{p}:{lineno}: prompt {pid!r} is {count} tokens, expected {expected_tokens}. "
                    "Regenerate the prompt set or update workload.prompt_tokens."
                )
            items.append(
                PromptItem(
                    prompt_id=pid,
                    messages=messages,
                    formatted_prompt=text,
                    token_count=count,
                )
            )
    if not items:
        raise PromptError(f"prompt set {p} is empty")
    counts = {it.token_count for it in items}
    if len(counts) != 1:
        raise PromptError(
            f"prompt set {p} has mixed token counts {sorted(counts)}; "
            "workloads require a fixed prompt length"
        )
    return items

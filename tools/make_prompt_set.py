#!/usr/bin/env python3
"""Generate fixed-length prompt sets for the pinned Qwen2.5 tokenizer.

Every prompt in a set renders through the frozen chat template to exactly the
requested number of tokens under the pinned tokenizer. Prompt sets are
committed JSONL files under benchmarks/prompts/ so runs are reproducible
without regenerating them.

Usage:
    python tools/make_prompt_set.py --name short_512 --tokens 512 --count 3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = REPO_ROOT / "models" / "tokenizer"
PROMPTS_DIR = REPO_ROOT / "benchmarks" / "prompts"

SYSTEM = (
    "You are a precise technical assistant helping a systems engineer study "
    "local LLM inference performance. Answer directly and concisely."
)

TOPICS = [
    "memory bandwidth limits for batch-one autoregressive decoding",
    "how prefill compute differs from decode memory traffic",
    "why time to first token grows with prompt length",
    "how KV cache size scales with context length and batch size",
    "why quantization reduces model weight bytes but not activation compute",
    "how concurrency changes queueing delay and aggregate throughput",
    "what coefficient of variation reveals about run-to-run noise",
    "why thermal state can shift sustained token generation rate",
    "how prompt caching avoids recomputing an unchanged prefix",
    "what p95 latency hides inside an average request",
    "how unified memory differs from discrete VRAM accounting",
    "why roofline estimates are idealized upper bounds, not promises",
]

# Common words that tokenize to exactly one token with a leading space in the
# pinned Qwen2.5 tokenizer. Verified at generation time.
FILLER_WORDS = [
    "data", "system", "model", "memory", "cache", "token", "batch", "kernel",
    "layer", "thread", "device", "server", "client", "request", "output",
    "input", "speed", "latency", "result", "measure", "sample", "window",
    "state", "value", "table", "record", "report", "method", "number",
]


def render(tokenizer, content: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def make_prompt(tokenizer, target: int, seed: int, topic: str, filler: list[str]) -> dict:
    rng = random.Random(seed)
    sentence_pool = [
        "Consider {topic} in the context of a single-stream local inference benchmark.",
        "Record the runtime version, model revision, sampling parameters, and warmup policy.",
        "Distinguish client-observed timing from server-side instrumentation when interpreting numbers.",
        "Keep the prompt length fixed so prefill work is comparable across requests.",
        "Report run-level medians and spread rather than a single unqualified number.",
        "Explain what the measurement does and does not generalize to on other hardware.",
        "Separate prefill cost from decode cost when reading time to first token and per-token latency.",
        "Check that output token counts match the requested generation budget before summarizing.",
    ]
    sentences = [s.format(topic=topic) for s in sentence_pool[:6]]
    rng.shuffle(sentences)
    content = " ".join(sentences)
    text = render(tokenizer, content)
    n = count_tokens(tokenizer, text)
    # If the natural sentences alone exceed the target, trim words from the end.
    while n > target:
        words = content.rsplit(" ", 1)
        if len(words) < 2:
            raise SystemExit(f"cannot trim prompt to {target} tokens")
        content = words[0].rstrip(".,;")
        text = render(tokenizer, content)
        n = count_tokens(tokenizer, text)
    # Pad one token at a time with verified single-token filler words.
    used = 0
    while n < target:
        progressed = False
        for _ in range(len(filler) * 2):
            w = rng.choice(filler)
            candidate = content + " " + w
            cand_text = render(tokenizer, candidate)
            cand_n = count_tokens(tokenizer, cand_text)
            if cand_n == n + 1:
                content = candidate
                text = cand_text
                n = cand_n
                used += 1
                progressed = True
                break
        if not progressed:
            raise SystemExit(f"stuck at {n} tokens while targeting {target}")
    # Final safety: if padding pushes right at the edge and the trailing template
    # merges, trim one filler word and retry.
    text = render(tokenizer, content)
    n = count_tokens(tokenizer, text)
    if n != target:
        raise SystemExit(f"internal error: rendered {n} tokens, expected {target}")
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": content},
        ]
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate an exact-token prompt set")
    parser.add_argument("--name", required=True, help="Output file stem, e.g. short_512")
    parser.add_argument("--tokens", type=int, required=True, help="Exact rendered prompt token count")
    parser.add_argument("--count", type=int, default=3, help="Number of prompts")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)
    filler: list[str] = []
    for w in FILLER_WORDS:
        # Accept only stable single-token words that stay one token in sequence.
        probe = " baseline." + (" " + w) * 3
        ids = tok(probe, add_special_tokens=False)["input_ids"]
        base = tok(" baseline.", add_special_tokens=False)["input_ids"]
        if len(ids) == len(base) + 3 and len(tok(" " + w, add_special_tokens=False)["input_ids"]) == 1:
            filler.append(w)
    if len(filler) < 8:
        raise SystemExit(f"too few single-token filler words: {filler}")

    out = PROMPTS_DIR / f"{args.name}.jsonl"
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(args.count):
        topic = TOPICS[(i + args.tokens) % len(TOPICS)]
        row = make_prompt(tok, args.tokens, seed=1000 * args.tokens + i, topic=topic, filler=filler)
        row = {"prompt_id": f"{args.name}_{i + 1:02d}", **row}
        rendered = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
        n = len(tok(rendered, add_special_tokens=False)["input_ids"])
        assert n == args.tokens, (n, args.tokens)
        lines.append(json.dumps(row, ensure_ascii=False))
        print(f"{row['prompt_id']}: {n} tokens, user chars={len(row['messages'][1]['content'])}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(lines)} prompts x {args.tokens} tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

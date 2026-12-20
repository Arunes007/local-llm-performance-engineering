#!/usr/bin/env python3
"""Fetch (or verify) the frozen primary-model artifacts from pinned revisions.

Downloads the two Qwen2.5-7B-Instruct Q4_K_M GGUF parts and the pinned
tokenizer files into --model-dir using huggingface_hub, then verifies byte
size and SHA-256 of every file against model_manifest.json. Existing files
with valid size and hash are skipped, so the command is safe to re-run on a
rented GPU host whose weights live on a persistent volume.

Typical use on the NVIDIA instance:

    python tools/fetch_model.py --model-dir /workspace/models
    export LLM_PERF_MODEL_DIR=/workspace/models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import manifest as manifest_mod  # noqa: E402


def _load_manifest(path: Path) -> dict[str, Any]:
    return manifest_mod.load_model_freeze(path)


def _artifact_plan(freeze: dict[str, Any], model_dir: Path) -> list[dict[str, Any]]:
    primary = freeze["primary"]
    gguf = primary["default_gguf"]
    plan: list[dict[str, Any]] = []
    for entry in gguf["files"]:
        plan.append(
            {
                "repo": gguf["source_repo"],
                "revision": gguf["source_revision"],
                "filename": entry["name"],
                "dest": model_dir / entry["name"],
                "size_bytes": int(entry["size_bytes"]),
                "sha256": entry["sha256"],
            }
        )
    tok_rev = primary["model_revision"]
    for fname, meta in primary["tokenizer_files"].items():
        plan.append(
            {
                "repo": primary["model_id"],
                "revision": tok_rev,
                "filename": fname,
                "dest": model_dir / "tokenizer" / fname,
                "size_bytes": int(meta["size_bytes"]),
                "sha256": meta["sha256"],
            }
        )
    return plan


def _is_valid(item: dict[str, Any], *, verify_hash: bool) -> bool:
    dest: Path = item["dest"]
    if not dest.is_file() or dest.stat().st_size != item["size_bytes"]:
        return False
    if not verify_hash:
        return True
    return manifest_mod.sha256_file(dest) == item["sha256"]


def fetch(model_dir: Path, manifest_path: Path, *, verify_hash: bool = True) -> int:
    freeze = _load_manifest(manifest_path)
    plan = _artifact_plan(freeze, model_dir)
    for item in plan:
        dest = item["dest"]
        if _is_valid(item, verify_hash=verify_hash):
            print(f"ok        {dest} ({item['size_bytes']} B)")
            continue
        if dest.exists():
            print(f"invalid   {dest} -> re-downloading")
            dest.unlink()
        dest.parent.mkdir(parents=True, exist_ok=True)
        from huggingface_hub import hf_hub_download

        print(
            f"download  {item['repo']}@{item['revision'][:12]}/{item['filename']} "
            f"({item['size_bytes']} B) -> {dest}",
            flush=True,
        )
        hf_hub_download(
            repo_id=item["repo"],
            filename=item["filename"],
            repo_type="model",
            revision=item["revision"],
            local_dir=str(dest.parent),
        )
        # hf_hub_download places the file at local_dir/filename; huggingface_hub
        # keeps a local cache but local_dir mirrors the repo layout.
        if not dest.is_file():
            raise SystemExit(f"download did not produce {dest}")
        if dest.stat().st_size != item["size_bytes"]:
            raise SystemExit(
                f"size mismatch for {dest}: {dest.stat().st_size} != {item['size_bytes']}"
            )
        if verify_hash and manifest_mod.sha256_file(dest) != item["sha256"]:
            raise SystemExit(f"SHA-256 mismatch for {dest}")
        print(f"verified  {dest}", flush=True)

    # Full verification of the frozen tree (also checks the chat-template hash).
    manifest_mod.verify_model_artifacts(freeze, model_dir, verify_hashes=verify_hash)
    print(f"model tree verified: {model_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models"), help="Destination model directory (default: models/)")
    parser.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "model_manifest.json"),
        help="Frozen model manifest (default: model_manifest.json)",
    )
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files, download nothing")
    parser.add_argument("--no-hash", action="store_true", help="Skip SHA-256 checks (size checks only; debugging)")
    parser.add_argument("--dry-run", action="store_true", help="List planned artifacts and whether they are valid")
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    freeze = _load_manifest(manifest_path)
    plan = _artifact_plan(freeze, model_dir)
    if args.dry_run:
        for item in plan:
            state = "valid" if _is_valid(item, verify_hash=not args.no_hash) else "missing_or_invalid"
            print(f"{state:18s} {item['dest']} ({item['size_bytes']} B)")
        return 0
    if args.verify_only:
        for item in plan:
            if not _is_valid(item, verify_hash=not args.no_hash):
                raise SystemExit(f"missing or invalid: {item['dest']}")
        manifest_mod.verify_model_artifacts(freeze, model_dir, verify_hashes=not args.no_hash)
        print(f"model tree verified: {model_dir}")
        return 0
    return fetch(model_dir, manifest_path, verify_hash=not args.no_hash)


if __name__ == "__main__":
    raise SystemExit(main())

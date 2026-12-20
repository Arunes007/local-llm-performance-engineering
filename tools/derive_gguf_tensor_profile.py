#!/usr/bin/env python3
"""Derive and validate the deterministic GGUF tensor profile for the frozen model.

The roofline estimator needs per-token weight traffic, not raw GGUF file size.
This tool parses the frozen GGUF headers read-only, computes exact tensor byte
sizes from GGML block geometry, verifies the files against model_manifest.json,
and writes a deterministic `gguf_tensor_profile.json` tied to the manifest
SHA-256 and GGUF file hashes.

Decode traffic model for the frozen dense, untied Qwen2.5-7B-Instruct:
  - every tensor is assumed read once per decoded token, except
  - `token_embd.weight` contributes one lookup row per decoded token, and
  - `output.weight` (untied output projection) is included in full.

Usage:
    python3 tools/derive_gguf_tensor_profile.py --model-dir models
    python3 tools/derive_gguf_tensor_profile.py --check
    python3 tools/derive_gguf_tensor_profile.py --check --verify-files --model-dir models

`--check` validates the checked-in profile against model_manifest.json. With
`--verify-files` it also verifies the frozen GGUF file hashes and re-derives the
profile from the GGUF headers to confirm an exact match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "model_manifest.json"
DEFAULT_PROFILE = REPO_ROOT / "gguf_tensor_profile.json"
PROFILE_SCHEMA_VERSION = "1.0"
PROFILE_FORMAT = "gguf-tensor-profile"

# GGML tensor types supported by this parser. Frozen tensors use F32, Q4_K and
# Q6_K; other dense types are listed so unsupported types fail clearly.
# Mapping: type id -> (name, elements per block, bytes per block).
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
}

# GGUF metadata scalar layout: value type id -> (struct format, byte size).
_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}

_TENSOR_EMBEDDING = "token_embd.weight"
_TENSOR_OUTPUT = "output.weight"


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"unexpected end of file while reading {n} bytes")
    return data


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_string(f: BinaryIO) -> str:
    n = _read_u64(f)
    return _read_exact(f, n).decode("utf-8")


def _skip_value(f: BinaryIO, value_type: int) -> None:
    if value_type in _SCALAR_FORMATS:
        f.seek(_SCALAR_FORMATS[value_type][1], os.SEEK_CUR)
    elif value_type == 7:  # BOOL
        f.seek(1, os.SEEK_CUR)
    elif value_type == 8:  # STRING
        f.seek(_read_u64(f), os.SEEK_CUR)
    elif value_type == 9:  # ARRAY
        element_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        for _ in range(count):
            _skip_value(f, element_type)
    else:
        raise ValueError(f"unsupported GGUF metadata value type {value_type}")


def _read_alignment(f: BinaryIO, value_type: int) -> int:
    if value_type == 4:
        value = _read_u32(f)
    elif value_type == 10:
        value = _read_u64(f)
    else:
        _skip_value(f, value_type)
        return 32
    return int(value) if value > 0 else 32


def tensor_nbytes(shape: list[int], ggml_type: int, *, tensor_name: str) -> int:
    if ggml_type not in GGML_TYPES:
        raise ValueError(f"unsupported GGML type id {ggml_type} for tensor {tensor_name}")
    type_name, block_size, block_bytes = GGML_TYPES[ggml_type]
    if not shape:
        raise ValueError(f"tensor {tensor_name} has no dimensions")
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel % block_size != 0:
        raise ValueError(
            f"tensor {tensor_name} ({type_name}) has {numel} elements, "
            f"not a multiple of block size {block_size}"
        )
    return (numel // block_size) * block_bytes


def tensor_row_nbytes(shape: list[int], ggml_type: int, *, tensor_name: str) -> int:
    if len(shape) < 2:
        raise ValueError(f"tensor {tensor_name} is not a 2-D+ matrix: {shape}")
    return tensor_nbytes([int(shape[0])], ggml_type, tensor_name=tensor_name)


def parse_gguf_file(path: Path) -> dict[str, Any]:
    """Parse one GGUF file header and tensor table without modifying it."""
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        alignment = 32
        for _ in range(kv_count):
            key = _read_string(f)
            value_type = _read_u32(f)
            if key == "general.alignment":
                alignment = _read_alignment(f, value_type)
            else:
                _skip_value(f, value_type)
        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = _read_string(f)
            n_dims = _read_u32(f)
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))) if n_dims else []
            ggml_type = _read_u32(f)
            offset = _read_u64(f)
            type_name, _, _ = GGML_TYPES.get(ggml_type, (f"type_{ggml_type}", 1, 1))
            nbytes = tensor_nbytes(dims, ggml_type, tensor_name=name)
            tensors.append(
                {
                    "name": name,
                    "shape": [int(d) for d in dims],
                    "ggml_type": type_name,
                    "offset": int(offset),
                    "bytes": int(nbytes),
                }
            )
        header_end = f.tell()
    data_start = ((header_end + alignment - 1) // alignment) * alignment
    tensor_data_bytes = sum(t["bytes"] for t in tensors)
    return {
        "gguf_version": int(version),
        "alignment": int(alignment),
        "tensor_count": int(tensor_count),
        "data_start_offset": int(data_start),
        "tensor_data_bytes": int(tensor_data_bytes),
        "non_tensor_overhead_bytes": int(file_size - tensor_data_bytes),
        "file_size_bytes": int(file_size),
        "tensors": tensors,
    }


def derive_profile(
    manifest_path: str | os.PathLike[str],
    model_dir: str | os.PathLike[str],
) -> dict[str, Any]:
    """Derive the deterministic tensor profile from frozen GGUF files."""
    manifest_path = Path(manifest_path)
    model_dir = Path(model_dir)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    primary = manifest["primary"]
    gguf = primary["default_gguf"]
    files_meta = gguf["files"]
    all_tensors: list[dict[str, Any]] = []
    files_out: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    for entry in files_meta:
        name = str(entry["name"])
        path = model_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen GGUF file: {path}")
        size = path.stat().st_size
        if size != int(entry["size_bytes"]):
            raise ValueError(f"size mismatch for {path}: {size} != {int(entry['size_bytes'])}")
        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}: {digest} != {entry['sha256']}")
        parsed = parse_gguf_file(path)
        parsed_files = parsed.pop("tensors")
        files_out.append(
            {
                "name": name,
                "size_bytes": int(size),
                "sha256": digest,
                **parsed,
            }
        )
        seen_files.add(name)
        for tensor in parsed_files:
            tensor_out = {"file": name, **tensor}
            all_tensors.append(tensor_out)

    by_name = {t["name"]: t for t in all_tensors}
    if len(by_name) != len(all_tensors):
        raise ValueError("duplicate tensor names across GGUF files")
    for required in (_TENSOR_EMBEDDING, _TENSOR_OUTPUT):
        if required not in by_name:
            raise ValueError(f"required tensor not found in frozen GGUF: {required}")

    embedding = by_name[_TENSOR_EMBEDDING]
    output = by_name[_TENSOR_OUTPUT]
    emb_type_id = next(
        tid for tid, meta in GGML_TYPES.items() if meta[0] == embedding["ggml_type"]
    )
    out_type_id = next(tid for tid, meta in GGML_TYPES.items() if meta[0] == output["ggml_type"])
    embedding_row_bytes = tensor_row_nbytes(
        embedding["shape"], emb_type_id, tensor_name=_TENSOR_EMBEDDING
    )
    tensor_data_bytes = sum(t["bytes"] for t in all_tensors)
    gguf_file_bytes = sum(f["size_bytes"] for f in files_out)
    weight_bytes_per_token = tensor_data_bytes - int(embedding["bytes"]) + embedding_row_bytes
    other_tensors_bytes = (
        tensor_data_bytes - int(embedding["bytes"]) - int(output["bytes"])
    )

    type_counts: dict[str, int] = {}
    for tensor in all_tensors:
        type_counts[tensor["ggml_type"]] = type_counts.get(tensor["ggml_type"], 0) + 1

    profile: dict[str, Any] = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profile_format": PROFILE_FORMAT,
        "generated_by": "tools/derive_gguf_tensor_profile.py",
        "model": {
            "model_id": primary["model_id"],
            "model_revision": primary["model_revision"],
            "architecture": primary.get("architecture"),
            "quant": gguf["quant"],
            "quant_method": gguf["quant_method"],
            "source_repo": gguf["source_repo"],
            "source_revision": gguf["source_revision"],
        },
        "manifest": {
            "path": manifest_path.name,
            "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        },
        "files": files_out,
        "totals": {
            "tensor_count": len(all_tensors),
            "tensor_data_bytes": int(tensor_data_bytes),
            "gguf_file_bytes": int(gguf_file_bytes),
            "non_tensor_overhead_bytes": int(gguf_file_bytes - tensor_data_bytes),
            "tensor_type_counts": {k: type_counts[k] for k in sorted(type_counts)},
        },
        "decode_weight_traffic": {
            "method": (
                "Batch-1 decode reads each tensor once per token, except token_embd.weight "
                "(one embedding row per token) and output.weight (untied LM head, read in full)."
            ),
            "embedding_tensor": _TENSOR_EMBEDDING,
            "embedding_shape": list(embedding["shape"]),
            "embedding_type": embedding["ggml_type"],
            "embedding_full_tensor_bytes": int(embedding["bytes"]),
            "embedding_row_bytes": int(embedding_row_bytes),
            "output_tensor": _TENSOR_OUTPUT,
            "output_shape": list(output["shape"]),
            "output_type": output["ggml_type"],
            "output_full_tensor_bytes": int(output["bytes"]),
            "other_tensors_bytes": int(other_tensors_bytes),
            "weight_bytes_per_token": int(weight_bytes_per_token),
            "output_share_of_weight_traffic": (
                int(output["bytes"]) / weight_bytes_per_token
            ),
            "embedding_row_share_of_weight_traffic": (
                int(embedding_row_bytes) / weight_bytes_per_token
            ),
        },
        "assumptions": [
            "Dense decoder-only model; all non-embedding, non-output tensors are read once per decoded token.",
            "Untied output projection (output.weight) is read in full per decoded token.",
            "GGUF metadata, tensor alignment padding and KV cache are not included in weight_bytes_per_token.",
            "KV-cache traffic is computed separately by tools/roofline_estimator.py from manifest model facts.",
        ],
        "tensors": all_tensors,
    }
    return profile


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(f"invalid GGUF tensor profile: {message}")


def validate_profile(
    profile: dict[str, Any],
    manifest_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Validate a checked-in tensor profile against model_manifest.json.

    Returns the validated decode weight-traffic block for the estimator.
    """
    manifest_path = Path(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    primary = manifest["primary"]
    gguf = primary["default_gguf"]

    _require(profile.get("schema_version") == PROFILE_SCHEMA_VERSION,
             f"schema_version must be {PROFILE_SCHEMA_VERSION!r}")
    _require(profile.get("profile_format") == PROFILE_FORMAT,
             f"profile_format must be {PROFILE_FORMAT!r}")
    meta = profile.get("manifest") or {}
    _require(meta.get("sha256") == manifest_sha,
             f"manifest sha256 {meta.get('sha256')!r} != {manifest_sha}")

    model = profile.get("model") or {}
    for key, expected in (
        ("model_id", primary["model_id"]),
        ("model_revision", primary["model_revision"]),
        ("quant", gguf["quant"]),
        ("quant_method", gguf["quant_method"]),
        ("source_repo", gguf["source_repo"]),
        ("source_revision", gguf["source_revision"]),
    ):
        _require(model.get(key) == expected, f"model.{key} does not match manifest")

    expected_files = [
        (str(e["name"]), int(e["size_bytes"]), str(e["sha256"])) for e in gguf["files"]
    ]
    files = profile.get("files") or []
    actual_files = [
        (str(f.get("name")), int(f.get("size_bytes", -1)), str(f.get("sha256")))
        for f in files
    ]
    _require(actual_files == expected_files, "files[] do not match manifest default_gguf.files")
    total_file_bytes = sum(int(e["size_bytes"]) for e in gguf["files"])
    if "total_size_bytes" in gguf:
        _require(total_file_bytes == int(gguf["total_size_bytes"]),
                 "manifest file sizes do not sum to total_size_bytes")

    tensors = profile.get("tensors") or []
    totals = profile.get("totals") or {}
    by_name: dict[str, dict[str, Any]] = {}
    type_counts: dict[str, int] = {}
    for t in tensors:
        name = str(t["name"])
        _require(name not in by_name, f"duplicate tensor {name}")
        by_name[name] = t
        ttype = str(t["ggml_type"])
        type_counts[ttype] = type_counts.get(ttype, 0) + 1
    tensor_data_bytes = sum(int(t["bytes"]) for t in tensors)
    _require(len(tensors) == int(totals.get("tensor_count", -1)),
             "totals.tensor_count != len(tensors)")
    _require(tensor_data_bytes == int(totals.get("tensor_data_bytes", -1)),
             "totals.tensor_data_bytes != sum(tensor bytes)")
    _require(total_file_bytes == int(totals.get("gguf_file_bytes", -1)),
             "totals.gguf_file_bytes != manifest file total")
    _require(int(totals.get("non_tensor_overhead_bytes", -1))
             == total_file_bytes - tensor_data_bytes,
             "totals.non_tensor_overhead_bytes mismatch")
    _require(totals.get("tensor_type_counts") == type_counts,
             "totals.tensor_type_counts mismatch")
    for f in files:
        file_tensors = [t for t in tensors if t.get("file") == f["name"]]
        _require(len(file_tensors) == int(f.get("tensor_count", -1)),
                 f"file {f['name']} tensor_count mismatch")
        _require(sum(int(t["bytes"]) for t in file_tensors)
                 == int(f.get("tensor_data_bytes", -1)),
                 f"file {f['name']} tensor_data_bytes mismatch")
        _require(int(f.get("non_tensor_overhead_bytes", -1))
                 == int(f["size_bytes"]) - int(f["tensor_data_bytes"]),
                 f"file {f['name']} non_tensor_overhead_bytes mismatch")

    traffic = profile.get("decode_weight_traffic") or {}
    emb = by_name.get(traffic.get("embedding_tensor", ""))
    out = by_name.get(traffic.get("output_tensor", ""))
    _require(emb is not None, "embedding tensor not found in tensors[]")
    _require(out is not None, "output tensor not found in tensors[]")
    type_id = {meta[0]: tid for tid, meta in GGML_TYPES.items()}
    _require(emb["ggml_type"] in type_id, f"unsupported embedding type {emb['ggml_type']}")
    _require(out["ggml_type"] in type_id, f"unsupported output type {out['ggml_type']}")
    emb_row = tensor_row_nbytes(emb["shape"], type_id[emb["ggml_type"]], tensor_name=emb["name"])
    expected_weight = tensor_data_bytes - int(emb["bytes"]) + emb_row
    _require(int(traffic.get("embedding_full_tensor_bytes", -1)) == int(emb["bytes"]),
             "embedding_full_tensor_bytes mismatch")
    _require(int(traffic.get("embedding_row_bytes", -1)) == emb_row,
             "embedding_row_bytes mismatch")
    _require(int(traffic.get("output_full_tensor_bytes", -1)) == int(out["bytes"]),
             "output_full_tensor_bytes mismatch")
    _require(int(traffic.get("other_tensors_bytes", -1))
             == tensor_data_bytes - int(emb["bytes"]) - int(out["bytes"]),
             "other_tensors_bytes mismatch")
    _require(int(traffic.get("weight_bytes_per_token", -1)) == expected_weight,
             "weight_bytes_per_token mismatch")
    _require(abs(float(traffic.get("output_share_of_weight_traffic", -1.0))
                 - int(out["bytes"]) / expected_weight) < 1e-12,
             "output_share_of_weight_traffic mismatch")
    _require(abs(float(traffic.get("embedding_row_share_of_weight_traffic", -1.0))
                 - emb_row / expected_weight) < 1e-15,
             "embedding_row_share_of_weight_traffic mismatch")
    return traffic


def format_summary(profile: dict[str, Any]) -> str:
    totals = profile["totals"]
    traffic = profile["decode_weight_traffic"]
    return (
        f"tensor profile: {totals['tensor_count']} tensors, "
        f"tensor data {totals['tensor_data_bytes']:,} B, "
        f"GGUF files {totals['gguf_file_bytes']:,} B, "
        f"non-tensor overhead {totals['non_tensor_overhead_bytes']:,} B\n"
        f"decode weight traffic: {traffic['weight_bytes_per_token']:,} B/token "
        f"(embedding one row of {traffic['embedding_row_bytes']:,} B; "
        f"output {traffic['output_full_tensor_bytes']:,} B = "
        f"{100 * traffic['output_share_of_weight_traffic']:.3f}% of weight traffic)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("LLM_PERF_MODEL_DIR") or str(REPO_ROOT / "models"),
        help="directory containing the frozen GGUF parts",
    )
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE),
                        help="profile path to write (derive mode) or validate (--check)")
    parser.add_argument("--check", action="store_true",
                        help="validate the checked-in profile against the manifest")
    parser.add_argument("--verify-files", action="store_true",
                        help="with --check: verify frozen GGUF hashes and re-derive the profile")
    args = parser.parse_args(argv)
    try:
        if args.check:
            profile_path = Path(args.profile)
            with open(profile_path, "r", encoding="utf-8") as f:
                profile = json.load(f)
            validate_profile(profile, args.manifest)
            if args.verify_files:
                derived = derive_profile(args.manifest, args.model_dir)
                if derived != profile:
                    raise ValueError(
                        "checked-in tensor profile differs from the profile derived "
                        "from the frozen GGUF files"
                    )
                print("frozen GGUF file hashes and headers verified")
            print(format_summary(profile))
            print(f"profile OK: {profile_path}")
            return 0
        profile = derive_profile(args.manifest, args.model_dir)
        out = Path(args.profile)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(format_summary(profile))
        print(f"wrote {out}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

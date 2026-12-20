"""Manifest, provenance and hardware metadata helpers.

Covers the required provenance fields of run_manifest.json (Appendix B),
git state for harness_git_sha, hardware/software capture for M1 Max and
NVIDIA hosts, and verification of the frozen primary-model artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


class ModelVerificationError(RuntimeError):
    """Raised when frozen model or tokenizer artifacts do not match the freeze."""


class ModelLockError(ModelVerificationError):
    """Raised when model_lock.yaml does not agree with model_manifest.json."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run_capture(cmd: list[str], timeout: float = 15.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def git_state(repo_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Return harness git commit and dirty flag.

    Raises RuntimeError when the harness is not a git repository with a commit,
    because harness_git_sha is a required manifest field.
    """
    repo = str(repo_root)
    sha = _run_capture(["git", "-C", repo, "rev-parse", "HEAD"])
    if not sha or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(
            "Cannot determine harness_git_sha: repository has no git commit yet. "
            "Commit the harness before running a benchmark so run manifests are traceable."
        )
    status = _run_capture(["git", "-C", repo, "status", "--porcelain"])
    if status is None:
        status = ""
    return {"sha": sha, "dirty": bool(status.strip())}


CONTAINER_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_CONTAINER_ENV_HINTS = (
    "container",
    "KUBERNETES_SERVICE_HOST",
    "VAST_CONTAINERLABEL",
    "DOCKER_CONTAINER",
)
_CONTAINER_IMAGE_ENV = (
    "LLM_PERF_CONTAINER_IMAGE",
    "LLM_PERF_CONTAINER_IMAGE_REF",
    "LLM_PERF_CONTAINER_IMAGE_DIGEST",
)
_CONTAINER_CGROUP_TOKENS = (
    "docker",
    "containerd",
    "kubepods",
    "libpod",
    "podman",
    "lxc",
    "vast",
)


def _container_detection_sources() -> list[str]:
    """Return the signals indicating this process is running in a container."""
    sources: list[str] = []
    for marker in ("/.dockerenv", "/run/.containerenv"):
        try:
            if Path(marker).exists():
                sources.append(marker)
        except OSError:
            pass
    for name in _CONTAINER_ENV_HINTS:
        if os.environ.get(name):
            sources.append(f"env:{name}")
    try:
        cgroup = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        cgroup = ""
    if any(token in cgroup for token in _CONTAINER_CGROUP_TOKENS):
        sources.append("/proc/1/cgroup")
    if any(os.environ.get(name, "").strip() for name in _CONTAINER_IMAGE_ENV):
        sources.append("env:LLM_PERF_CONTAINER_IMAGE")
    return list(dict.fromkeys(sources))


def _split_image_reference_digest(spec: str) -> tuple[str | None, str | None]:
    spec = spec.strip()
    if not spec:
        return None, None
    if "@" in spec:
        ref, digest = spec.rsplit("@", 1)
        return (ref.strip() or None), (digest.strip() or None)
    return spec, None


def collect_container_image() -> dict[str, Any]:
    """Capture the container image reference and digest for provenance.

    Container runs must provide a resolved ``sha256:`` digest. The operator
    resolves the digest on the host (for example with ``docker inspect``) and
    exports it via ``LLM_PERF_CONTAINER_IMAGE='repo:tag@sha256:<64 hex>'`` or
    via ``LLM_PERF_CONTAINER_IMAGE_REF`` + ``LLM_PERF_CONTAINER_IMAGE_DIGEST``.
    A detected container without a valid digest fails fast before any run
    output is written or modified.
    """
    sources = _container_detection_sources()
    detected = bool(sources)
    image_spec = os.environ.get("LLM_PERF_CONTAINER_IMAGE", "").strip()
    ref_env = os.environ.get("LLM_PERF_CONTAINER_IMAGE_REF", "").strip()
    digest_env = os.environ.get("LLM_PERF_CONTAINER_IMAGE_DIGEST", "").strip()
    reference: str | None = None
    digest: str | None = None
    if image_spec:
        reference, digest = _split_image_reference_digest(image_spec)
    if ref_env:
        ref_part, ref_digest = _split_image_reference_digest(ref_env)
        reference = ref_part or reference
        if ref_digest and not digest:
            digest = ref_digest
    if digest_env:
        digest = digest_env
    if digest is not None and not CONTAINER_DIGEST_RE.fullmatch(digest):
        raise RuntimeError(
            f"invalid container image digest {digest!r}: expected sha256:<64 lowercase hex>. "
            "Resolve the immutable digest on the host with "
            "`docker inspect --format '{{index .RepoDigests 0}}' <image-or-container>` "
            "(or the equivalent nerdctl/crictl command) and export "
            "LLM_PERF_CONTAINER_IMAGE='<repo>:<tag>@sha256:<digest>'."
        )
    resolved = bool(reference) and bool(digest) and bool(
        CONTAINER_DIGEST_RE.fullmatch(digest or "")
    )
    result: dict[str, Any] = {
        "detected": detected,
        "detection_sources": sources,
        "image_reference": reference,
        "image_digest": digest,
        "digest_required": detected,
        "digest_resolved": resolved,
    }
    if detected and not resolved:
        raise RuntimeError(
            "container runtime detected but the container image sha256 digest is unresolved. "
            "Record immutable image provenance before benchmarking: on the host run "
            "`docker inspect --format '{{index .RepoDigests 0}}' <image-or-container>` "
            "(or the equivalent nerdctl/crictl command), then export "
            "LLM_PERF_CONTAINER_IMAGE='<repo>:<tag>@sha256:<digest>' "
            "(or LLM_PERF_CONTAINER_IMAGE_REF and LLM_PERF_CONTAINER_IMAGE_DIGEST) and re-run. "
            f"Detection signals: {', '.join(sources)}."
        )
    return result


def _darwin_hardware() -> dict[str, Any]:
    chip = _run_capture(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "unknown"
    mem_s = _run_capture(["sysctl", "-n", "hw.memsize"])
    memory_bytes = int(mem_s) if mem_s and mem_s.isdigit() else 0
    if memory_bytes <= 0:
        raise RuntimeError("Could not determine hw.memsize on Darwin")
    product_version = _run_capture(["sw_vers", "-productVersion"]) or platform.mac_ver()[0] or "unknown"
    build = _run_capture(["sw_vers", "-buildVersion"]) or ""
    os_version = f"macOS {product_version}" + (f" ({build})" if build else "")
    is_apple = platform.machine() == "arm64"
    return {
        "platform": "apple_silicon" if is_apple else "cpu",
        "chip": chip,
        "gpu_name": chip if is_apple else None,
        "memory_bytes": memory_bytes,
        "memory_type": "unified_memory" if is_apple else "system_ram",
        "system_ram_bytes": memory_bytes,
        "os_version": os_version,
        "driver_version": None,
        "cuda_version": None,
    }


def _linux_hardware() -> dict[str, Any]:
    chip = ""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                chip = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    chip = chip or platform.processor() or "unknown"

    ram_bytes = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_bytes = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass

    os_version = f"Linux {platform.release()}"
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                os_version = f"{line.split('=', 1)[1].strip().strip(chr(34))} (kernel {platform.release()})"
                break
    except OSError:
        pass

    nvidia_smi = shutil.which("nvidia-smi")
    gpu_name = None
    vram_bytes = None
    driver_version = None
    cuda_version = None
    if nvidia_smi:
        out = _run_capture(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
        if out:
            first = out.splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                gpu_name = parts[0]
                try:
                    vram_bytes = int(float(parts[1])) * 1024 * 1024
                except ValueError:
                    vram_bytes = None
                driver_version = parts[2]
        full = _run_capture([nvidia_smi])
        if full:
            m = re.search(r"CUDA Version:\s*([0-9.]+)", full)
            if m:
                cuda_version = m.group(1)

    if gpu_name:
        return {
            "platform": "nvidia",
            "chip": chip,
            "gpu_name": gpu_name,
            "memory_bytes": vram_bytes or ram_bytes,
            "memory_type": "vram",
            "system_ram_bytes": ram_bytes or None,
            "os_version": os_version,
            "driver_version": driver_version,
            "cuda_version": cuda_version,
        }
    return {
        "platform": "cpu",
        "chip": chip,
        "gpu_name": None,
        "memory_bytes": ram_bytes or 0,
        "memory_type": "system_ram",
        "system_ram_bytes": ram_bytes or None,
        "os_version": os_version,
        "driver_version": None,
        "cuda_version": None,
    }


def collect_hardware() -> dict[str, Any]:
    """Capture host hardware/software metadata into run_manifest hardware shape."""
    if sys.platform == "darwin":
        return _darwin_hardware()
    if sys.platform.startswith("linux"):
        return _linux_hardware()
    raise RuntimeError(f"Unsupported platform: {sys.platform}")


def load_model_freeze(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_lock(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load model_lock.yaml (the human-readable frozen primary-model lock)."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not isinstance(data.get("primary"), dict):
        raise ModelLockError(f"{path}: model lock must be a mapping with a primary block")
    return data


def _require_lock(cond: bool, message: str) -> None:
    if not cond:
        raise ModelLockError(f"model_lock.yaml does not match model_manifest.json: {message}")


def verify_model_lock(lock: dict[str, Any], freeze: dict[str, Any]) -> None:
    """Cross-check model_lock.yaml against the machine-verified manifest.

    model_manifest.json is the hash source of truth verified against the files
    on disk; model_lock.yaml is the explicit frozen record of model, artifact,
    revisions, hashes, licence, conversion notes and comparison rules. Both
    must agree before every run.
    """
    try:
        lp = lock["primary"]
        fp = freeze["primary"]
    except (KeyError, TypeError) as exc:
        raise ModelLockError(f"model lock/manifest missing primary block: {exc}") from exc
    for key in ("model_id", "model_revision", "tokenizer_revision", "license"):
        _require_lock(lp.get(key) == fp.get(key), f"primary.{key}: {lp.get(key)!r} != {fp.get(key)!r}")

    lock_tok = lp.get("tokenizer_files") or {}
    freeze_tok = fp.get("tokenizer_files") or {}
    _require_lock(set(lock_tok) == set(freeze_tok), "tokenizer_files set differs")
    for name, meta in freeze_tok.items():
        entry = lock_tok.get(name) or {}
        _require_lock(
            int(entry.get("size_bytes", -1)) == int(meta["size_bytes"])
            and entry.get("sha256") == meta["sha256"],
            f"tokenizer_files.{name} differs",
        )

    lct = lp.get("chat_template") or {}
    fct = fp.get("chat_template") or {}
    _require_lock(lct.get("sha256") == fct.get("sha256"), "chat_template.sha256 differs")
    _require_lock(int(lct.get("chars", -1)) == int(fct["chars"]), "chat_template.chars differs")

    artifacts = lp.get("artifacts") or {}
    gguf = artifacts.get("cross_hardware_gguf") or {}
    fgguf = fp.get("default_gguf") or {}
    for key in ("quant", "quant_method", "source_repo", "source_revision"):
        _require_lock(
            gguf.get(key) == fgguf.get(key),
            f"cross_hardware_gguf.{key}: {gguf.get(key)!r} != {fgguf.get(key)!r}",
        )
    _require_lock(
        int(gguf.get("total_size_bytes", -1)) == int(fgguf["total_size_bytes"]),
        "cross_hardware_gguf.total_size_bytes differs",
    )
    lf = [
        (str(e["name"]), int(e["size_bytes"]), str(e["sha256"]))
        for e in (gguf.get("files") or [])
    ]
    ff = [(str(e["name"]), int(e["size_bytes"]), str(e["sha256"])) for e in fgguf["files"]]
    _require_lock(lf == ff, "cross_hardware_gguf.files differ")

    rt = fp.get("runtime_artifacts") or {}
    for lock_key, manifest_key in (("mlx_4bit", "mlx_4bit"), ("vllm_awq_int4", "awq")):
        la = artifacts.get(lock_key) or {}
        fa = rt.get(manifest_key) or {}
        for key in ("quant", "quant_method", "source_repo", "source_revision"):
            _require_lock(
                la.get(key) == fa.get(key),
                f"{lock_key}.{key}: {la.get(key)!r} != {fa.get(key)!r}",
            )
        lfiles = [
            (str(e["name"]), int(e["size_bytes"]), str(e["sha256"]))
            for e in (la.get("files") or [])
        ]
        ffiles = [
            (str(e["name"]), int(e["size_bytes"]), str(e["sha256"]))
            for e in (fa.get("files") or [])
        ]
        _require_lock(lfiles == ffiles, f"{lock_key}.files differ")


def verify_model_artifacts(
    freeze: dict[str, Any],
    model_dir: str | os.PathLike[str],
    *,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Verify the frozen primary GGUF + tokenizer files and return run fields.

    Checks existence, byte size and (unless disabled) SHA-256 of every file
    listed in model_manifest.json, plus the chat-template SHA-256.
    """
    primary = freeze["primary"]
    model_dir = Path(model_dir)
    gguf = primary["default_gguf"]
    gguf_paths: list[Path] = []
    hashes_checked = 0
    for entry in gguf["files"]:
        path = model_dir / entry["name"]
        if not path.is_file():
            raise ModelVerificationError(f"Missing frozen GGUF file: {path}")
        size = path.stat().st_size
        if size != int(entry["size_bytes"]):
            raise ModelVerificationError(
                f"Size mismatch for {path}: {size} != {int(entry['size_bytes'])}"
            )
        if verify_hashes:
            digest = sha256_file(path)
            if digest != entry["sha256"]:
                raise ModelVerificationError(
                    f"SHA-256 mismatch for {path}: {digest} != {entry['sha256']}"
                )
            hashes_checked += 1
        gguf_paths.append(path)

    tokenizer_dir = model_dir / "tokenizer"
    for fname, meta in primary["tokenizer_files"].items():
        path = tokenizer_dir / fname
        if not path.is_file():
            raise ModelVerificationError(f"Missing pinned tokenizer file: {path}")
        size = path.stat().st_size
        if size != int(meta["size_bytes"]):
            raise ModelVerificationError(f"Size mismatch for {path}: {size} != {meta['size_bytes']}")
        if verify_hashes:
            digest = sha256_file(path)
            if digest != meta["sha256"]:
                raise ModelVerificationError(
                    f"SHA-256 mismatch for {path}: {digest} != {meta['sha256']}"
                )
            hashes_checked += 1

    tok_cfg_path = tokenizer_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    template = tok_cfg.get("chat_template")
    if not isinstance(template, str) or not template:
        raise ModelVerificationError("tokenizer_config.json has no chat_template string")
    template_sha = sha256_text(template)
    if template_sha != primary["chat_template"]["sha256"]:
        raise ModelVerificationError(
            "Chat template SHA-256 mismatch: "
            f"{template_sha} != {primary['chat_template']['sha256']}"
        )

    return {
        "model_path": str(gguf_paths[0]),
        "gguf_paths": [str(p) for p in gguf_paths],
        "tokenizer_dir": str(tokenizer_dir),
        "hashes_checked": hashes_checked,
        "primary_model": {
            "role": primary["role"],
            "model_id": primary["model_id"],
            "model_revision": primary["model_revision"],
            "tokenizer_revision": primary["tokenizer_revision"],
            "quant": gguf["quant"],
            "quant_method": gguf["quant_method"],
            "conversion": gguf["conversion"],
            "chat_template_sha": primary["chat_template"]["sha256"],
            "quant_source": {
                "repo": gguf["source_repo"],
                "revision": gguf["source_revision"],
                "files": [
                    {
                        "name": e["name"],
                        "size_bytes": int(e["size_bytes"]),
                        "sha256": e["sha256"],
                    }
                    for e in gguf["files"]
                ],
            },
        },
    }


def write_json(path: str | os.PathLike[str], data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, p)


def append_jsonl(path: str | os.PathLike[str], row: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(path: str | os.PathLike[str]) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str | os.PathLike[str]) -> list[Any]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])

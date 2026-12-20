"""Lightweight process, host and accelerator telemetry sampler.

Samples the llama-server process RSS (and USS/private memory when psutil
exposes it) plus system memory, swap and optional `pmset -g therm` fields at a
fixed cadence. On NVIDIA hosts it additionally samples device-level GPU memory
through `nvidia-smi` at a slower cadence, so the 5 Hz host sampling loop is not
perturbed by spawning a helper process on every tick. Writes one JSON object
per line to telemetry.jsonl and keeps peak values for the run manifest's
`peak_memory` (process scope) and `device_memory` (device VRAM, scope device)
records. Process RSS and device VRAM are never combined into one number.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import psutil

from benchmarks.manifest import utc_now_iso

NVIDIA_SMI_SOURCE = (
    "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits "
    "(device-level used VRAM for all processes on the GPU)"
)


def read_nvidia_gpu_memory() -> dict[str, Any] | None:
    """Return current device-level NVIDIA GPU memory totals, or None if unavailable.

    `nvidia-smi` reports memory in MiB with ``nounits``; values are converted to
    bytes. The reading is device-wide (all processes on each GPU), not a
    per-process accounting of llama-server.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index = int(parts[0])
            used_mib = float(parts[1])
            total_mib = float(parts[2])
        except ValueError:
            continue
        gpus.append(
            {
                "index": index,
                "used_bytes": int(used_mib * 1024 * 1024),
                "total_bytes": int(total_mib * 1024 * 1024),
            }
        )
    if not gpus:
        return None
    return {
        "gpus": gpus,
        "used_bytes": sum(int(g["used_bytes"]) for g in gpus),
        "total_bytes": sum(int(g["total_bytes"]) for g in gpus),
    }


def read_pmset_thermal() -> dict[str, Any]:
    """Parse `pmset -g therm` if available (macOS only). Best effort."""
    if platform.system() != "Darwin":
        return {}
    try:
        out = subprocess.run(
            ["pmset", "-g", "therm"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    fields: dict[str, Any] = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            key = k.strip().lower().replace(" ", "_")
            try:
                fields[key] = int(v.strip())
            except ValueError:
                fields[key] = v.strip()
    return fields


class TelemetrySampler:
    """Background sampler attached to an adapter's server PID."""

    def __init__(
        self,
        pid_getter: Callable[[], int | None],
        log_path: str | Path,
        *,
        interval_s: float = 0.2,
        thermal: bool | str = "auto",
        thermal_interval_s: float = 2.0,
        device_memory: bool | str = "auto",
        device_memory_interval_s: float = 1.0,
    ) -> None:
        self.pid_getter = pid_getter
        self.log_path = Path(log_path)
        self.interval_s = max(0.05, float(interval_s))
        if thermal == "auto":
            self.thermal = platform.system() == "Darwin"
        else:
            self.thermal = bool(thermal)
        self.thermal_interval_s = float(thermal_interval_s)
        if device_memory == "auto":
            self.device_memory = shutil.which("nvidia-smi") is not None
        else:
            self.device_memory = bool(device_memory)
        self.device_memory_interval_s = max(self.interval_s, float(device_memory_interval_s))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._file = None
        self._error: str | None = None
        self._samples = 0
        self._peak_rss = 0
        self._peak_uss = 0
        self._peak_vms = 0
        self._peak_system_used = 0
        self._peak_swap_used = 0
        self._pids_seen: set[int] = set()
        self._device_samples = 0
        self._peak_device_used = 0
        self._first_device_used: int | None = None
        self._device_total = 0
        self.started_wall = utc_now_iso()

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("telemetry already started")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.log_path, "w", encoding="utf-8")
        self._thread = threading.Thread(target=self._run, name="telemetry-sampler", daemon=True)
        self._thread.start()
        # Give the sampler a moment to start so its first sample sees the process early.
        time.sleep(min(0.05, self.interval_s))

    def _run(self) -> None:
        proc: psutil.Process | None = None
        last_thermal = -1e18
        last_device = -1e18
        try:
            while not self._stop.is_set():
                now_mono = time.monotonic()
                sample: dict[str, Any] = {
                    "t_ns": time.monotonic_ns(),
                    "wall_time": utc_now_iso(),
                }
                pid = None
                try:
                    pid = self.pid_getter()
                except Exception as exc:  # noqa: BLE001
                    sample["pid_error"] = f"{type(exc).__name__}: {exc}"
                if pid:
                    try:
                        if proc is None or proc.pid != pid:
                            proc = psutil.Process(pid)
                            with self._lock:
                                self._pids_seen.add(pid)
                        mi = proc.memory_info()
                        sample["pid"] = pid
                        sample["rss_bytes"] = int(mi.rss)
                        sample["vms_bytes"] = int(mi.vms)
                        rss = int(mi.rss)
                        vms = int(mi.vms)
                        uss = None
                        try:
                            mfi = proc.memory_full_info()
                            u = getattr(mfi, "uss", None)
                            if u is not None:
                                uss = int(u)
                                sample["uss_bytes"] = uss
                        except (psutil.Error, OSError):
                            pass
                        with self._lock:
                            self._peak_rss = max(self._peak_rss, rss)
                            self._peak_vms = max(self._peak_vms, vms)
                            if uss is not None:
                                self._peak_uss = max(self._peak_uss, uss)
                    except (psutil.NoSuchProcess, psutil.ZombieProcess):
                        sample["pid"] = pid
                        sample["process_state"] = "exited"
                        proc = None
                    except (psutil.Error, OSError) as exc:
                        sample["process_error"] = f"{type(exc).__name__}"
                else:
                    sample["pid_pending"] = True

                try:
                    vm = psutil.virtual_memory()
                    sm = psutil.swap_memory()
                    used = int(vm.total - vm.available)
                    sample["system_used_bytes"] = used
                    sample["system_available_bytes"] = int(vm.available)
                    sample["swap_used_bytes"] = int(sm.used)
                    with self._lock:
                        self._peak_system_used = max(self._peak_system_used, used)
                        self._peak_swap_used = max(self._peak_swap_used, int(sm.used))
                except (psutil.Error, OSError):
                    pass

                if self.thermal and (now_mono - last_thermal) >= self.thermal_interval_s:
                    last_thermal = now_mono
                    therm = read_pmset_thermal()
                    if therm:
                        sample["thermal"] = therm

                if self.device_memory and (now_mono - last_device) >= self.device_memory_interval_s:
                    last_device = now_mono
                    dev = read_nvidia_gpu_memory()
                    if dev is not None:
                        sample["device_memory"] = {
                            "used_bytes": int(dev["used_bytes"]),
                            "total_bytes": int(dev["total_bytes"]),
                            "gpus": dev.get("gpus", []),
                        }
                        with self._lock:
                            self._device_samples += 1
                            if self._first_device_used is None:
                                self._first_device_used = int(dev["used_bytes"])
                            self._peak_device_used = max(
                                self._peak_device_used, int(dev["used_bytes"])
                            )
                            self._device_total = max(
                                self._device_total, int(dev["total_bytes"])
                            )

                line = json.dumps(sample, ensure_ascii=False)
                assert self._file is not None
                self._file.write(line + "\n")
                with self._lock:
                    self._samples += 1
                if self._samples % 10 == 0:
                    self._file.flush()
                self._stop.wait(self.interval_s)
        except Exception as exc:  # noqa: BLE001
            self._error = f"{type(exc).__name__}: {exc}"
        finally:
            if self._file is not None:
                try:
                    self._file.flush()
                    self._file.close()
                except OSError:
                    pass

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            device_memory: dict[str, Any] | None = None
            if self._device_samples > 0:
                device_memory = {
                    "samples": self._device_samples,
                    "peak_used_bytes": self._peak_device_used,
                    "first_sample_bytes": self._first_device_used,
                    "total_bytes": self._device_total,
                    "memory_type": "vram",
                    "scope": "device",
                    "source": NVIDIA_SMI_SOURCE,
                }
            return {
                "samples": self._samples,
                "peak_rss_bytes": self._peak_rss,
                "peak_uss_bytes": self._peak_uss or None,
                "peak_vms_bytes": self._peak_vms,
                "peak_system_used_bytes": self._peak_system_used,
                "peak_swap_used_bytes": self._peak_swap_used,
                "device_memory": device_memory,
                "pids_seen": sorted(self._pids_seen),
                "error": self._error,
                "started_wall": self.started_wall,
            }

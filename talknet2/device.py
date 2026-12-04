"""Unified cross-vendor compute backend helper (Intel XPU, NVIDIA CUDA, AMD ROCm, MPS, CPU, ONNX DirectML)."""

from __future__ import annotations

import contextlib
import os
import platform
from dataclasses import dataclass
from typing import Any, Iterator

import torch


@dataclass
class AcceleratorInfo:
    backend: str  # "cuda", "xpu", "mps", "cpu"
    index: int
    name: str
    total_memory_gb: float | None
    is_integrated_shared: bool = False
    vendor: str = "unknown"


def _has_xpu() -> bool:
    return hasattr(torch, "xpu") and callable(getattr(torch.xpu, "is_available", None)) and bool(torch.xpu.is_available())


def _has_cuda() -> bool:
    return torch.cuda.is_available()


def _has_mps() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _total_system_ram_gb() -> float | None:
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 2)
        else:
            if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
                total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                return round(total / (1024 ** 3), 2)
    except Exception:
        pass
    return None


def list_accelerators() -> list[AcceleratorInfo]:
    """Enumerate all PyTorch accelerators visible in this environment."""
    found: list[AcceleratorInfo] = []

    if _has_cuda():
        vendor = "amd-rocm" if _is_rocm() else "nvidia"
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            mem_gb: float | None = None
            try:
                props = torch.cuda.get_device_properties(i)
                mem_gb = round(props.total_memory / (1024 ** 3), 2)
            except Exception:
                pass
            found.append(
                AcceleratorInfo(
                    backend="cuda",
                    index=i,
                    name=name,
                    total_memory_gb=mem_gb,
                    is_integrated_shared=False,
                    vendor=vendor,
                )
            )

    if _has_xpu():
        sys_ram = _total_system_ram_gb()
        for i in range(torch.xpu.device_count()):
            try:
                name = torch.xpu.get_device_name(i)
            except Exception:
                name = f"Intel XPU {i}"
            mem_gb = None
            try:
                props = torch.xpu.get_device_properties(i)
                mem_gb = round(props.total_memory / (1024 ** 3), 2)
            except Exception:
                mem_gb = sys_ram
            # Lunar Lake / Core Ultra integrated Arc (e.g., Arc 140V / 130V) uses shared system memory
            is_igpu = any(tok in name.lower() for tok in ("140v", "130v", "graphics", "integrated", "uhd", "iris"))
            found.append(
                AcceleratorInfo(
                    backend="xpu",
                    index=i,
                    name=name,
                    total_memory_gb=mem_gb,
                    is_integrated_shared=is_igpu,
                    vendor="intel",
                )
            )

    if _has_mps():
        found.append(
            AcceleratorInfo(
                backend="mps",
                index=0,
                name="Apple Silicon MPS",
                total_memory_gb=_total_system_ram_gb(),
                is_integrated_shared=True,
                vendor="apple",
            )
        )

    found.append(
        AcceleratorInfo(
            backend="cpu",
            index=0,
            name=platform.processor() or "CPU",
            total_memory_gb=_total_system_ram_gb(),
            is_integrated_shared=True,
            vendor="cpu",
        )
    )
    return found


def _best_cuda_index() -> int:
    best_i, best_mem = 0, -1
    for i in range(torch.cuda.device_count()):
        try:
            mem = int(torch.cuda.get_device_properties(i).total_memory)
        except Exception:
            mem = 0
        if mem > best_mem:
            best_mem = mem
            best_i = i
    return best_i


def _best_xpu_index() -> int:
    best_i, best_mem = 0, -1
    for i in range(torch.xpu.device_count()):
        try:
            mem = int(getattr(torch.xpu.get_device_properties(i), "total_memory", 0) or 0)
        except Exception:
            mem = 0
        if mem > best_mem:
            best_mem = mem
            best_i = i
    return best_i


def select_device(preferred: str | None = None) -> torch.device:
    """Resolve the active torch.device cleanly across NVIDIA, Intel XPU, AMD ROCm, MPS, and CPU."""
    pref = (preferred or os.environ.get("TALKNET_DEVICE") or "auto").strip().lower()

    if pref and pref not in ("auto", "same"):
        parts = pref.split(":", 1)
        base = parts[0]
        req_idx: int | None = None
        if len(parts) == 2 and parts[1].isdigit():
            req_idx = int(parts[1])
        if base == "cuda" and _has_cuda():
            cnt = torch.cuda.device_count()
            idx = req_idx if (req_idx is not None and 0 <= req_idx < cnt) else _best_cuda_index()
            return torch.device(f"cuda:{idx}")
        if base == "xpu" and _has_xpu():
            cnt = torch.xpu.device_count()
            idx = req_idx if (req_idx is not None and 0 <= req_idx < cnt) else _best_xpu_index()
            return torch.device(f"xpu:{idx}")
        if base == "mps" and _has_mps():
            return torch.device("mps")
        if base == "cpu":
            return torch.device("cpu")
        # Fall through to auto if requested backend is unavailable

    if _has_cuda():
        return torch.device(f"cuda:{_best_cuda_index()}")
    if _has_xpu():
        return torch.device(f"xpu:{_best_xpu_index()}")
    if _has_mps():
        return torch.device("mps")
    return torch.device("cpu")


def device_type(device: torch.device | str) -> str:
    return torch.device(device).type


def empty_cache(device: torch.device | str | None = None) -> None:
    dt = device_type(device) if device is not None else None
    try:
        if (dt in (None, "cuda")) and _has_cuda():
            torch.cuda.empty_cache()
        if (dt in (None, "xpu")) and _has_xpu():
            torch.xpu.empty_cache()
        if (dt in (None, "mps")) and _has_mps() and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def synchronize(device: torch.device | str | None = None) -> None:
    dt = device_type(device) if device is not None else None
    try:
        if (dt in (None, "cuda")) and _has_cuda():
            torch.cuda.synchronize()
        elif (dt in (None, "xpu")) and _has_xpu():
            torch.xpu.synchronize()
        elif (dt in (None, "mps")) and _has_mps() and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
    except Exception:
        pass


def supports_bf16(device: torch.device | str) -> bool:
    dt = device_type(device)
    try:
        if dt == "cuda":
            return bool(torch.cuda.is_bf16_supported())
        if dt == "xpu":
            fn = getattr(torch.xpu, "is_bf16_supported", None)
            return bool(fn()) if callable(fn) else True
        if dt == "cpu":
            return True
    except Exception:
        return False
    return False


def available_memory_gb(device: torch.device | str) -> float | None:
    """Return total device memory in GB (handles Intel XPU shared memory safely)."""
    dev = torch.device(device)
    try:
        if dev.type == "cuda" and _has_cuda():
            idx = dev.index or 0
            return round(torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3), 2)
        if dev.type == "xpu" and _has_xpu():
            idx = dev.index or 0
            props = torch.xpu.get_device_properties(idx)
            if getattr(props, "total_memory", 0):
                return round(props.total_memory / (1024 ** 3), 2)
            return _total_system_ram_gb()
    except Exception:
        pass
    return _total_system_ram_gb()


@contextlib.contextmanager
def autocast_ctx(
    device: torch.device | str,
    enabled: bool = False,
    dtype: torch.dtype | None = None,
) -> Iterator[None]:
    """Cross-backend autocast context manager (safe no-op when disabled or unsupported)."""
    if not enabled:
        yield
        return
    dt = device_type(device)
    if dt not in ("cuda", "xpu", "cpu"):
        yield
        return
    use_dtype = dtype
    if use_dtype is None:
        use_dtype = torch.bfloat16 if supports_bf16(device) else torch.float16
    if dt == "cpu" and use_dtype == torch.float16:
        use_dtype = torch.bfloat16
    with torch.amp.autocast(device_type=dt, dtype=use_dtype, enabled=True):
        yield


def get_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return []


def _format_accelerator_entry(a: AcceleratorInfo) -> dict[str, Any]:
    device_id = f"{a.backend}:{a.index}" if a.backend in ("cuda", "xpu") else a.backend
    if a.total_memory_gb:
        mem_txt = f" ({a.total_memory_gb:.0f} GB{' shared' if a.is_integrated_shared else ''})"
    else:
        mem_txt = ""
    return {
        "device_id": device_id,
        "label": f"{device_id} - {a.name}{mem_txt}",
        "backend": a.backend,
        "index": a.index,
        "name": a.name,
        "vendor": a.vendor,
        "total_memory_gb": a.total_memory_gb,
        "is_integrated_shared": a.is_integrated_shared,
    }


def get_system_info(active_device: torch.device | str | None = None) -> dict[str, Any]:
    """Return rich hardware/runtime diagnostics for the startup check and System UI tab."""
    dev = select_device() if active_device is None else torch.device(active_device)
    accels = list_accelerators()
    onnx_providers = get_onnx_providers()
    warnings: list[str] = []

    if dev.type == "cpu":
        if "DmlExecutionProvider" in onnx_providers:
            warnings.append(
                "PyTorch is on CPU, but ONNX DirectML is available. Enable ONNX inference acceleration for GPU speed on AMD/Intel."
            )
        else:
            warnings.append(
                "Running on CPU only. For Intel Arc (Core Ultra 200V/140V) run setup with --intel; for NVIDIA run --nvidia; for AMD run --amd-rocm or --directml."
            )

    # Pick active accelerator details
    active_info = next(
        (a for a in accels if a.backend == dev.type and a.index == (dev.index or 0)),
        accels[-1],
    )

    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "hip_version": getattr(torch.version, "hip", None),
        "xpu_available": _has_xpu(),
        "cuda_available": _has_cuda(),
        "mps_available": _has_mps(),
        "active_device": str(dev),
        "active_backend": dev.type,
        "active_name": active_info.name,
        "active_vendor": active_info.vendor,
        "active_memory_gb": active_info.total_memory_gb,
        "is_shared_memory": active_info.is_integrated_shared,
        "bf16_supported": supports_bf16(dev),
        "system_ram_gb": _total_system_ram_gb(),
        "onnx_providers": onnx_providers,
        "accelerators": [_format_accelerator_entry(a) for a in accels],
        "warnings": warnings,
    }

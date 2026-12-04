"""Isolated venv and GPU-pinned subprocess runtime for optional heavy engines (VoxCPM2, Seed-VC V1 F0)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from talknet2.config import ROOT_DIR

ENGINE_SPECS: dict[str, dict[str, Any]] = {
    "voxcpm": {
        "repo_name": "VoxCPM",
        "repo_url": "https://github.com/OpenBMB/VoxCPM.git",
        "env_name": "voxcpm",
        "packages": [
            "transformers>=4.46.0,<5.0",
            "einops",
            "inflect",
            "addict",
            "datasets>=3,<4",
            "huggingface-hub<1.0",
            "pydantic",
            "tqdm",
            "simplejson",
            "sortedcontainers",
            "soundfile",
            "librosa",
            "matplotlib",
            "argbind",
            "safetensors",
            "tensorboardX",
            "modelscope",
            "pyyaml",
            "scipy",
        ],
    },
    "seedvc": {
        "repo_name": "seed-vc",
        "repo_url": "https://github.com/Plachtaa/seed-vc.git",
        "env_name": "seedvc",
        "packages": [
            "accelerate",
            "scipy",
            "librosa",
            "huggingface-hub>=0.28.1,<1.0",
            "munch",
            "einops",
            "descript-audio-codec",
            "pydub",
            "resemblyzer",
            "jiwer",
            "transformers==4.46.3",
            "soundfile",
            "hydra-core==1.3.2",
            "antlr4-python3-runtime==4.9.3",
            "pyyaml",
            "matplotlib",
            "tqdm",
            "omegaconf",
        ],
    },
}


def _venv_python(env_dir: Path) -> Path:
    if platform.system() == "Windows":
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


def resolve_engine_python(engine_name: str, cache_dir: str | Path) -> Optional[Path]:
    """Locate the isolated Python executable for an engine (checks .cache/engines first, then .cache/exp_envs)."""
    spec = ENGINE_SPECS[engine_name]
    cdir = Path(cache_dir)
    for base in (cdir / "engines", cdir / "exp_envs"):
        py = _venv_python(base / spec["env_name"])
        if py.exists():
            return py
    return None


def resolve_engine_repo(engine_name: str, cache_dir: str | Path) -> Optional[Path]:
    """Locate the cloned repo directory for an engine (checks .cache/engines/repos first, then .cache/exp_repos)."""
    spec = ENGINE_SPECS[engine_name]
    cdir = Path(cache_dir)
    for base in (cdir / "engines" / "repos", cdir / "exp_repos"):
        repo = base / spec["repo_name"]
        if repo.exists() and repo.is_dir():
            return repo
    return None


def engine_status(cache_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Report installation status for each isolated engine."""
    out: dict[str, dict[str, Any]] = {}
    for key in ENGINE_SPECS:
        py = resolve_engine_python(key, cache_dir)
        repo = resolve_engine_repo(key, cache_dir)
        out[key] = {
            "installed": bool(py is not None and repo is not None),
            "python": str(py) if py else None,
            "repo": str(repo) if repo else None,
        }
    return out


def _resolve_pci_cuda_index(torch_idx: int) -> Optional[str]:
    """Match a PyTorch CUDA device index to its nvidia-smi PCI_BUS_ID index so multi-GPU pinning is exact."""
    try:
        target_name = torch.cuda.get_device_name(torch_idx).strip().lower()
    except Exception:
        return None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        matches: list[str] = []
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",", 1)]
            if len(parts) == 2 and parts[1].lower() == target_name:
                matches.append(parts[0])
        if len(matches) == 1:
            return matches[0]
        # Fallback if duplicate identical GPU names exist: check PCI bus id directly when available
        props = torch.cuda.get_device_properties(torch_idx)
        pci_bus = getattr(props, "pci_bus_id", None)
        if pci_bus is not None:
            proc2 = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            for line in proc2.stdout.splitlines():
                parts = [p.strip() for p in line.split(",", 1)]
                if len(parts) == 2:
                    bus_hex = parts[1].split(":")[-2] if ":" in parts[1] else ""
                    if bus_hex and int(bus_hex, 16) == int(pci_bus):
                        return parts[0]
    except Exception:
        pass
    return None


def find_ffmpeg_dir() -> Optional[str]:
    """Locate ffmpeg binary directory if installed locally or bundled."""
    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).parent)
    candidates = [
        Path(r"A:\TalkNetOffline\ffmpeg\bin"),
        ROOT_DIR / "ffmpeg" / "bin",
    ]
    for c in candidates:
        if (c / "ffmpeg.exe").exists() or (c / "ffmpeg").exists():
            return str(c)
    return None


def build_subprocess_env(device: torch.device | str) -> dict[str, str]:
    """Build an environment dict pinned strictly to the requested torch.device."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    ff_dir = find_ffmpeg_dir()
    if ff_dir:
        env["PATH"] = ff_dir + os.pathsep + env.get("PATH", "")

    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda":
        idx = int(dev.index or 0)
        pci_idx = _resolve_pci_cuda_index(idx)
        if pci_idx is not None:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = pci_idx
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(idx)
    elif dev.type == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    return env


def ensure_engine_installed(
    engine_name: str,
    cache_dir: str | Path,
    progress_cb: Optional[Callable[[str, float, str], None]] = None,
) -> tuple[Path, Path]:
    """Return (python_exe, repo_dir), auto-bootstrapping via git + uv if missing."""
    py = resolve_engine_python(engine_name, cache_dir)
    repo = resolve_engine_repo(engine_name, cache_dir)
    if py is not None and repo is not None:
        return py, repo

    spec = ENGINE_SPECS[engine_name]
    cdir = Path(cache_dir)
    eng_dir = cdir / "engines"
    repo_dir = eng_dir / "repos" / spec["repo_name"]
    env_dir = eng_dir / spec["env_name"]
    eng_dir.mkdir(parents=True, exist_ok=True)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)

    if repo is None:
        if progress_cb:
            progress_cb("setup", 0.05, f"Cloning {spec['repo_name']}...")
        subprocess.run(
            ["git", "clone", "--depth", "1", spec["repo_url"], str(repo_dir)],
            check=True,
        )
        repo = repo_dir

    if py is None:
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError(
                f"Engine '{engine_name}' is not installed and 'uv' was not found on PATH. "
                f"Install uv or set up {env_dir}."
            )
        if progress_cb:
            progress_cb("setup", 0.15, f"Creating isolated Python 3.12 env for {engine_name}...")
        subprocess.run([uv, "venv", "--python", "3.12", str(env_dir)], check=True)
        py = _venv_python(env_dir)
        if progress_cb:
            progress_cb("setup", 0.35, f"Installing PyTorch into {engine_name} env...")
        subprocess.run(
            [
                uv, "pip", "install", "--python", str(py),
                "torch", "torchaudio",
                "--index-url", "https://download.pytorch.org/whl/cu128",
            ],
            check=True,
        )
        if engine_name == "voxcpm":
            subprocess.run([uv, "pip", "install", "--python", str(py), "-e", str(repo), "--no-deps"], check=True)
        if progress_cb:
            progress_cb("setup", 0.70, f"Installing {engine_name} dependencies...")
        subprocess.run([uv, "pip", "install", "--python", str(py), *spec["packages"]], check=True)

    return py, repo


def run_streaming_subprocess(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    on_line: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stop_early_event: Optional[threading.Event] = None,
    graceful_signal_on_stop_early: bool = False,
) -> int:
    """Run a child process streaming merged stdout/stderr lines while honoring cancel and stop-early."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail_lines: list[str] = []
    sent_stop_early = False

    def _watcher():
        nonlocal sent_stop_early
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                try:
                    proc.terminate()
                except Exception:
                    pass
                return
            if stop_early_event is not None and stop_early_event.is_set() and not sent_stop_early:
                sent_stop_early = True
                if graceful_signal_on_stop_early:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            threading.Event().wait(0.3)

    wt = threading.Thread(target=_watcher, daemon=True)
    wt.start()

    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        tail_lines.append(line)
        if len(tail_lines) > 40:
            tail_lines = tail_lines[-40:]
        if on_line:
            on_line(line)

    rc = proc.wait()
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Job cancelled by user.")
    if rc != 0 and not (sent_stop_early and graceful_signal_on_stop_early):
        excerpt = "\n".join(tail_lines[-12:])
        raise RuntimeError(f"Subprocess failed (exit {rc}):\n{excerpt}")
    return rc

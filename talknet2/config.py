"""Configuration and path management for ControllableTalkNet 2.0."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent


def _default_extra_model_dirs() -> list[str]:
    dirs: list[str] = []
    # Auto-detect existing legacy offline installs if present on the machine (read-only)
    candidates = [
        Path(r"A:\TalkNetOffline\ControllableTalkNet\models"),
        Path.home() / "ControllableTalkNet" / "models",
    ]
    env_dirs = os.environ.get("TALKNET_MODELS_DIR", "")
    if env_dirs:
        for p in env_dirs.split(os.pathsep):
            if p.strip():
                dirs.append(p.strip())
    for c in candidates:
        if c.exists() and str(c) not in dirs:
            dirs.append(str(c))
    return dirs


@dataclass
class AppConfig:
    device: str = "auto"
    train_device: str = "same"  # "same" = follow device, or explicit e.g. "cuda:1", "xpu:0", "cpu"
    models_dir: str = str(ROOT_DIR / "models")
    extra_model_dirs: list[str] = field(default_factory=_default_extra_model_dirs)
    rvc_models_dir: str = str(ROOT_DIR / "models" / "rvc")
    cache_dir: str = str(ROOT_DIR / ".cache")
    outputs_dir: str = str(ROOT_DIR / "outputs")
    archive_dir: str = str(ROOT_DIR / "outputs" / "archived_audio_clips")
    training_dir: str = str(ROOT_DIR / "training_runs")
    reference_dir: str = str(ROOT_DIR / "reference_audio")
    horsewords_path: str = str(ROOT_DIR / "horsewords.clean")
    default_pitch_extractor: str = "rmvpe"  # rmvpe | fcpe | torchcrepe
    lru_voice_cache_size: int = 3
    use_onnx_inference: bool = False  # Auto-recommended on DirectML/CPU
    whisper_model: str = "openai/whisper-large-v3-turbo"
    host: str = "127.0.0.1"
    port: int = 8050

    def ensure_dirs(self) -> None:
        for d in (
            self.models_dir,
            self.rvc_models_dir,
            self.cache_dir,
            self.outputs_dir,
            self.archive_dir,
            self.training_dir,
            self.reference_dir,
        ):
            Path(d).mkdir(parents=True, exist_ok=True)

    def all_model_dirs(self) -> list[Path]:
        out: list[Path] = []
        for p in [self.models_dir, *self.extra_model_dirs]:
            path = Path(p)
            if path.exists() and path not in out:
                out.append(path)
        return out

    def find_shared_asset(self, filename: str) -> Path | None:
        """Find shared model assets (hifisr, hifirec, vqgan32_universal_57000.ckpt, rmvpe.pt, etc.)."""
        search_roots = [
            Path(self.models_dir),
            Path(self.cache_dir) / "assets",
            *[Path(d) for d in self.extra_model_dirs],
        ]
        for root in search_roots:
            cand = root / filename
            if cand.exists():
                return cand
        return None

    def save(self, path: Path | None = None) -> None:
        target = path or (ROOT_DIR / "config.local.json")
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        target = path or (ROOT_DIR / "config.local.json")
        cfg = cls()
        if target.exists():
            try:
                data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
                for k, v in data.items():
                    if hasattr(cfg, k):
                        setattr(cfg, k, v)
            except Exception:
                pass
        cfg.ensure_dirs()
        return cfg

"""Seed-VC V2 (Plachtaa/seed-vc) speech + accent/style + timbre conversion wrapper."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml

SEED_VC_REPO_URL = "https://github.com/Plachtaa/seed-vc.git"


class SeedVCEngine:
    """Lazy-loading thread-safe Seed-VC V2 wrapper (supports accent/style conversion & timbre conversion)."""

    def __init__(self, device: torch.device | str = "cpu", cache_dir: str | Path = ".cache"):
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir)
        self.repo_dir = self.cache_dir / "repos" / "seed-vc"
        self.weights_dir = self.cache_dir / "seed_vc"
        self._wrapper: Optional[Any] = None
        self._lock = threading.RLock()

    def is_available(self) -> dict[str, Any]:
        missing: list[str] = []
        for mod in ("hydra", "omegaconf", "munch", "pydub", "librosa", "transformers"):
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        repo_ready = (self.repo_dir / "modules" / "v2" / "vc_wrapper.py").exists()
        return {
            "installed": len(missing) == 0,
            "repo_cloned": repo_ready,
            "loaded": self._wrapper is not None,
            "missing_packages": missing,
            "repo_dir": str(self.repo_dir),
        }

    def _ensure_repo(self) -> Path:
        if (self.repo_dir / "modules" / "v2" / "vc_wrapper.py").exists():
            return self.repo_dir
        self.repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", SEED_VC_REPO_URL, str(self.repo_dir)],
            check=True,
        )
        return self.repo_dir

    def _ensure_loaded(self) -> Any:
        with self._lock:
            if self._wrapper is not None:
                return self._wrapper

            repo_dir = self._ensure_repo()
            repo_str = str(repo_dir.resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

            self.weights_dir.mkdir(parents=True, exist_ok=True)

            # Ensure Seed-VC downloads checkpoints into .cache/seed_vc instead of creating ./checkpoints in CWD
            from huggingface_hub import hf_hub_download
            import hf_utils

            cache_root = str(self.weights_dir)

            def _cached_hf_dl(repo_id: str, model_filename: str = "pytorch_model.bin", config_filename: Optional[str] = None):
                model_path = hf_hub_download(repo_id=repo_id, filename=model_filename, cache_dir=cache_root)
                if config_filename is None:
                    return model_path
                config_path = hf_hub_download(repo_id=repo_id, filename=config_filename, cache_dir=cache_root)
                return model_path, config_path

            hf_utils.load_custom_model_from_hf = _cached_hf_dl
            import modules.v2.vc_wrapper as vw_mod
            from modules.bigvgan.bigvgan import BigVGAN, load_hparams_from_json

            vw_mod.load_custom_model_from_hf = _cached_hf_dl

            def _compat_bigvgan_from_pretrained(
                cls,
                *,
                model_id: str,
                cache_dir: Optional[str] = None,
                local_files_only: bool = False,
                use_cuda_kernel: bool = False,
                **kwargs: Any,
            ):
                cfg_f = hf_hub_download(
                    repo_id=model_id,
                    filename="config.json",
                    cache_dir=cache_dir or cache_root,
                    local_files_only=local_files_only,
                )
                wt_f = hf_hub_download(
                    repo_id=model_id,
                    filename="bigvgan_generator.pt",
                    cache_dir=cache_dir or cache_root,
                    local_files_only=local_files_only,
                )
                m = cls(load_hparams_from_json(cfg_f), use_cuda_kernel=use_cuda_kernel)
                ckpt = torch.load(wt_f, map_location="cpu", weights_only=False)
                try:
                    m.load_state_dict(ckpt["generator"])
                except RuntimeError:
                    m.remove_weight_norm()
                    m.load_state_dict(ckpt["generator"])
                return m

            BigVGAN._from_pretrained = classmethod(_compat_bigvgan_from_pretrained)  # type: ignore[method-assign]

            from hydra.utils import instantiate
            from omegaconf import DictConfig

            cfg_path = repo_dir / "configs" / "v2" / "vc_wrapper.yaml"
            raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw_cfg.get("vocoder"), dict):
                raw_cfg["vocoder"]["use_cuda_kernel"] = False

            orig_cwd = os.getcwd()
            orig_torch_load = torch.load

            def _compat_torch_load(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("weights_only", False)
                return orig_torch_load(*args, **kwargs)

            try:
                os.chdir(repo_str)
                torch.load = _compat_torch_load  # type: ignore[assignment]
                cfg = DictConfig(raw_cfg)
                wrapper = instantiate(cfg)
                wrapper.load_checkpoints()
            finally:
                torch.load = orig_torch_load  # type: ignore[assignment]
                os.chdir(orig_cwd)

            wrapper.to(self.device)
            wrapper.eval()
            wrapper.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=torch.float32, device=self.device)
            self._wrapper = wrapper
            return wrapper

    @torch.inference_mode()
    def convert(
        self,
        source_audio_path: str | Path,
        target_voice_path: str | Path,
        convert_style: bool = True,
        diffusion_steps: int = 30,
        length_adjust: float = 1.0,
        intelligibility_cfg_rate: float = 0.7,
        similarity_cfg_rate: float = 0.7,
        top_p: float = 0.9,
        temperature: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> tuple[np.ndarray, int, dict[str, float]]:
        """Run Seed-VC V2 conversion. Returns (float32_audio, sample_rate, timings_ms)."""
        import time

        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        wrapper = self._ensure_loaded()
        timings["load_seedvc"] = round((time.perf_counter() - t0) * 1000.0, 1)

        src = str(Path(source_audio_path))
        tgt = str(Path(target_voice_path))
        if not Path(src).exists():
            raise FileNotFoundError(f"Source audio not found: {src}")
        if not Path(tgt).exists():
            raise FileNotFoundError(f"Target voice prompt not found: {tgt}")

        with self._lock:
            t1 = time.perf_counter()
            captured: list[np.ndarray] = []
            orig_stream = wrapper._stream_wave_chunks

            def _capture_stream(*args: Any, **kwargs: Any):
                res = orig_stream(*args, **kwargs)
                if len(res) >= 5 and res[4] is not None:
                    captured.append(np.asarray(res[4], dtype=np.float32))
                return res

            wrapper._stream_wave_chunks = _capture_stream
            try:
                gen = wrapper.convert_voice_with_streaming(
                    source_audio_path=src,
                    target_audio_path=tgt,
                    diffusion_steps=int(diffusion_steps),
                    length_adjust=float(length_adjust),
                    intelligebility_cfg_rate=float(intelligibility_cfg_rate),
                    similarity_cfg_rate=float(similarity_cfg_rate),
                    top_p=float(top_p),
                    temperature=float(temperature),
                    repetition_penalty=float(repetition_penalty),
                    convert_style=bool(convert_style),
                    anonymization_only=False,
                    device=self.device,
                    dtype=torch.float32,
                    stream_output=False,
                )
                for _ in gen:
                    pass
            finally:
                wrapper._stream_wave_chunks = orig_stream

            if not captured:
                raise RuntimeError("Seed-VC produced no audio output.")
            audio = np.clip(captured[-1].reshape(-1).astype(np.float32), -1.0, 1.0)
            timings["seedvc_infer"] = round((time.perf_counter() - t1) * 1000.0, 1)
            return audio, int(wrapper.sr), timings

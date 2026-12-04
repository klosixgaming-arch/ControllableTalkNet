"""Resemble AI Chatterbox (TTS zero-shot voice cloning + VC speech-to-speech) wrapper."""

from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch


class ChatterboxEngine:
    """Lazy-loading thread-safe wrapper for ChatterboxTTS and ChatterboxVC."""

    def __init__(self, device: torch.device | str = "cpu", cache_dir: str | Path = ".cache"):
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir)
        self._tts_model: Optional[Any] = None
        self._vc_model: Optional[Any] = None
        self._lock = threading.RLock()

    def is_available(self) -> dict[str, Any]:
        missing: list[str] = []
        for mod in ("chatterbox", "perth", "s3tokenizer", "conformer", "diffusers", "pyloudnorm"):
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        return {
            "installed": len(missing) == 0,
            "tts_loaded": self._tts_model is not None,
            "vc_loaded": self._vc_model is not None,
            "missing_packages": missing,
        }

    def _ensure_tts(self) -> Any:
        with self._lock:
            if self._tts_model is None:
                from chatterbox.tts import ChatterboxTTS

                dev_arg = str(self.device)
                self._tts_model = ChatterboxTTS.from_pretrained(device=dev_arg)
            return self._tts_model

    def _ensure_vc(self) -> Any:
        with self._lock:
            if self._vc_model is None:
                from chatterbox.vc import ChatterboxVC

                dev_arg = str(self.device)
                self._vc_model = ChatterboxVC.from_pretrained(device=dev_arg)
            return self._vc_model

    @torch.inference_mode()
    def generate_tts(
        self,
        text: str,
        target_voice_path: str | Path,
        exaggeration: float = 0.55,
        cfg_weight: float = 0.50,
        temperature: float = 0.80,
    ) -> tuple[np.ndarray, int, dict[str, float]]:
        """Synthesize expressive zero-shot speech cloning the target voice prompt."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Text prompt cannot be empty for Chatterbox TTS.")
        tgt = Path(target_voice_path)
        if not tgt.exists():
            raise FileNotFoundError(f"Target voice prompt not found: {tgt}")

        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        model = self._ensure_tts()
        timings["load_chatterbox_tts"] = round((time.perf_counter() - t0) * 1000.0, 1)

        with self._lock:
            t1 = time.perf_counter()
            wav_t = model.generate(
                clean_text,
                audio_prompt_path=str(tgt),
                exaggeration=float(exaggeration),
                cfg_weight=float(cfg_weight),
                temperature=float(temperature),
            )
            audio = wav_t.squeeze().detach().cpu().numpy().astype(np.float32).reshape(-1)
            audio = np.clip(audio, -1.0, 1.0)
            timings["chatterbox_tts"] = round((time.perf_counter() - t1) * 1000.0, 1)
            return audio, int(getattr(model, "sr", 24000)), timings

    @torch.inference_mode()
    def convert_vc(
        self,
        source_audio_path: str | Path,
        target_voice_path: str | Path,
    ) -> tuple[np.ndarray, int, dict[str, float]]:
        """Convert source audio speaking/delivery into the target voice timbre via ChatterboxVC."""
        src = Path(source_audio_path)
        tgt = Path(target_voice_path)
        if not src.exists():
            raise FileNotFoundError(f"Source audio not found: {src}")
        if not tgt.exists():
            raise FileNotFoundError(f"Target voice prompt not found: {tgt}")

        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        model = self._ensure_vc()
        timings["load_chatterbox_vc"] = round((time.perf_counter() - t0) * 1000.0, 1)

        with self._lock:
            t1 = time.perf_counter()
            wav_t = model.generate(audio=str(src), target_voice_path=str(tgt))
            audio = wav_t.squeeze().detach().cpu().numpy().astype(np.float32).reshape(-1)
            audio = np.clip(audio, -1.0, 1.0)
            timings["chatterbox_vc"] = round((time.perf_counter() - t1) * 1000.0, 1)
            return audio, int(getattr(model, "sr", 24000)), timings

"""Cross-vendor Whisper ASR (works natively on Intel XPU, NVIDIA CUDA, AMD ROCm, Apple MPS, and CPU)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from talknet2.audio.io import resample_audio
from talknet2.device import supports_bf16
from talknet2.models.vocab import normalize_spoken_text


@dataclass
class TranscriptResult:
    raw_text: str
    normalized_text: str
    chunks: list[dict[str, Any]]
    language: str
    model_id: str


class WhisperTranscriber:
    """Lazy-loaded HuggingFace transformers Whisper runner (zero CUDA-only CTranslate2 dependency)."""

    def __init__(self, device: torch.device | str = "cpu", model_id: str = "openai/whisper-large-v3-turbo"):
        self.device = torch.device(device)
        self.model_id = model_id
        self._pipe = None
        self._loaded_model_id: Optional[str] = None

    def _ensure_loaded(self, model_id: Optional[str] = None):
        target = model_id or self.model_id
        if self._pipe is not None and self._loaded_model_id == target:
            return self._pipe

        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        # Use float16/bfloat16 on CUDA/XPU for fast inference, float32 on CPU
        if self.device.type == "cuda":
            dtype = torch.float16
        elif self.device.type == "xpu":
            dtype = torch.bfloat16 if supports_bf16(self.device) else torch.float16
        else:
            dtype = torch.float32

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            target,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        model.to(self.device).eval()
        processor = AutoProcessor.from_pretrained(target)

        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            dtype=dtype,
            device=self.device,
        )
        self._loaded_model_id = target
        return self._pipe

    @torch.inference_mode()
    def transcribe(
        self,
        audio: np.ndarray,
        sr: int,
        language: str = "en",
        return_timestamps: bool = False,
        model_id: Optional[str] = None,
    ) -> TranscriptResult:
        pipe = self._ensure_loaded(model_id)
        wav16 = resample_audio(audio, sr, 16000) if sr != 16000 else np.asarray(audio, dtype=np.float32)
        if wav16.ndim > 1:
            wav16 = wav16.mean(axis=-1)
        wav16 = np.asarray(wav16, dtype=np.float32)

        # Whisper requires return_timestamps=True for long-form audio (> 30s / > 3000 mel frames).
        is_long_form = len(wav16) > 29 * 16000
        effective_timestamps = bool(return_timestamps or is_long_form)

        gen_kwargs: dict[str, Any] = {"task": "transcribe"}
        if language and language.lower() != "auto":
            gen_kwargs["language"] = language

        res = pipe(
            {"array": wav16, "sampling_rate": 16000},
            return_timestamps=effective_timestamps,
            generate_kwargs=gen_kwargs,
        )
        raw = str(res.get("text", "")).strip()
        if not raw and res.get("chunks"):
            raw = " ".join(str(c.get("text", "")).strip() for c in res["chunks"] if str(c.get("text", "")).strip())
        chunks = list(res.get("chunks", [])) if return_timestamps else []
        norm = normalize_spoken_text(raw)
        return TranscriptResult(
            raw_text=raw,
            normalized_text=norm,
            chunks=chunks,
            language=language,
            model_id=self._loaded_model_id or self.model_id,
        )

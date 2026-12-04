"""Fairseq-free ContentVec / HuBERT feature extractor via HuggingFace transformers (works on CUDA/XPU/ROCm/CPU)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from talknet2.audio.io import resample_audio

CONTENTVEC_HF_REPO = "lengyue233/content-vec-best"


class ContentVecExtractor:
    """
    Loads ContentVec-768 via `transformers.HubertModel` (zero fairseq dependency!).
    Supports both RVC v2 (768-dim layer 12) and RVC v1 (256-dim via final_proj if present).
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        repo_id: str = CONTENTVEC_HF_REPO,
        cache_dir: Optional[str] = None,
    ):
        self.device = torch.device(device)
        self.repo_id = repo_id
        self.cache_dir = cache_dir
        self._model: Optional[nn.Module] = None

    def load(self) -> nn.Module:
        if self._model is None:
            from transformers import HubertModel

            # Use local HF cache cleanly; safetensors/pytorch_model.bin both supported
            model = HubertModel.from_pretrained(self.repo_id, cache_dir=self.cache_dir)
            self._model = model.to(self.device).eval()
        return self._model

    @torch.inference_mode()
    def extract_features(
        self,
        audio: np.ndarray,
        sr: int,
        version: str = "v2",
    ) -> torch.Tensor:
        """
        Extract ContentVec features for RVC.
        Returns tensor of shape [1, T_50hz, 768] (v2) or [1, T_50hz, 256] (v1).
        """
        model = self.load()
        wav16 = resample_audio(audio, sr, 16000) if sr != 16000 else np.asarray(audio, dtype=np.float32)
        if wav16.size < 320:
            wav16 = np.pad(wav16, (0, 320 - wav16.size))

        feats = torch.from_numpy(wav16).float().unsqueeze(0).to(self.device)
        # Match RVC ContentVec normalization (zero mean, unit variance per utterance)
        feats = F.layer_norm(feats, feats.shape[1:])

        out = model(feats, output_hidden_states=True)
        if version == "v1" and hasattr(model, "final_proj"):
            h = out.hidden_states[9]
            return model.final_proj(h).float()
        # RVC v2 uses layer 12 (last hidden state, 768 dims, 50 Hz frame rate = hop 320 @ 16 kHz)
        return out.last_hidden_state.float()

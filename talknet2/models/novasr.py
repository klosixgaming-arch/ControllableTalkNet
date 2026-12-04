"""Pure-PyTorch NovaSR (52 KB) ultra-fast 48 kHz neural audio super-resolution for legacy 22.05 kHz voices."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from talknet2.audio.io import resample_audio
from talknet2.models.bigvgan import Activation1d, SnakeBeta

NOVASR_REPO = "YatharthS/NovaSR"
NOVASR_CKPT = "pytorch_model_v2.bin"


class NovaAMPBlock0(nn.Module):
    """Lightweight single-branch anti-aliased periodic residual block from NovaSR v2."""

    def __init__(self, channels: int = 32, kernel_size: int = 11):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.convs1 = nn.ModuleList([nn.Conv1d(channels, channels, kernel_size, 1, padding=pad)])
        self.convs2 = nn.ModuleList([nn.Conv1d(channels, channels, kernel_size, 1, padding=pad)])
        self.activations = nn.ModuleList(
            [
                Activation1d(SnakeBeta(channels, alpha_logscale=True)),
                Activation1d(SnakeBeta(channels, alpha_logscale=True)),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = self.convs2[0](self.activations[1](self.convs1[0](self.activations[0](x))))
        return xt + x[:, :, : xt.shape[2]]


class NovaSRNet(nn.Module):
    """52 KB NovaSR 16 kHz -> 48 kHz waveform super-resolution network."""

    def __init__(self):
        super().__init__()
        self.dec = nn.Module()
        self.dec.conv_pre = nn.Conv1d(1, 32, 7, 1, padding=3)
        self.dec.resblocks = nn.ModuleList([NovaAMPBlock0(32, 11)])
        self.dec.conv_post = nn.Conv1d(32, 1, 7, 1, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dec.conv_pre(x)
        x = F.interpolate(x, int(x.shape[-1] * 3), mode="linear", align_corners=False)
        x = self.dec.resblocks[0](x)
        return torch.tanh(self.dec.conv_post(x))


class NovaSRUpsampler:
    """Thread-safe 48 kHz NovaSR super-resolution wrapper (XPU/CUDA/ROCm/MPS/CPU, ~34 ms on CPU)."""

    def __init__(self, device: torch.device | str = "cpu", cache_dir: Optional[str | Path] = ".cache"):
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(".cache")
        ckpt_p = hf_hub_download(NOVASR_REPO, NOVASR_CKPT)
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        net = NovaSRNet()
        net.load_state_dict(sd, strict=True)
        self.model = net.to(self.device).eval()

    @torch.inference_mode()
    def superres(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Upsample input waveform at `sr` Hz to crystal-clear 48,000 Hz float32 [-1, 1]."""
        wav = np.asarray(audio, dtype=np.float32)
        if wav.size == 0:
            return wav, 48000

        wav_16k = resample_audio(wav, int(sr), 16000) if int(sr) != 16000 else wav
        chunk_16k = 20 * 16000
        overlap_16k = int(0.25 * 16000)

        if len(wav_16k) <= chunk_16k:
            t_in = torch.from_numpy(wav_16k).view(1, 1, -1).to(self.device).float()
            out = self.model(t_in)[0, 0].detach().cpu().numpy().astype(np.float32)
            return np.clip(out, -1.0, 1.0), 48000

        step_16k = chunk_16k - overlap_16k
        ov_48k = overlap_16k * 3
        chunks: list[np.ndarray] = []
        pos = 0
        total = len(wav_16k)
        while pos < total:
            end = min(pos + chunk_16k, total)
            t_in = torch.from_numpy(wav_16k[pos:end]).view(1, 1, -1).to(self.device).float()
            sub = self.model(t_in)[0, 0].detach().cpu().numpy().astype(np.float32)
            chunks.append(np.clip(sub, -1.0, 1.0))
            if end >= total:
                break
            pos += step_16k

        out = chunks[0]
        for nxt in chunks[1:]:
            ov = min(ov_48k, len(out), len(nxt))
            if ov > 0:
                fade = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                blended = out[-ov:] * (1.0 - fade) + nxt[:ov] * fade
                out = np.concatenate([out[:-ov], blended, nxt[ov:]])
            else:
                out = np.concatenate([out, nxt])

        return np.clip(out, -1.0, 1.0).astype(np.float32), 48000

"""Pure-PyTorch BigVGAN-48k (256-mel, hop=480, 100 fps) vocoder and mel spectrogram extractor.

Zero custom CUDA C++ extensions; runs natively on Intel Arc XPU, NVIDIA CUDA, AMD ROCm, Apple MPS, and CPU.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch.nn.utils import remove_weight_norm, weight_norm

BIGVGAN_48K_REPO = "kiriyamaX/bigvgan_48khz_256band"
BIGVGAN_48K_CKPT = "g_48_00850000"
BIGVGAN_48K_CFG = "bigvgan_48khz_256band_config.json"


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    """Compute alias-free Kaiser-windowed sinc 1D filter of shape [1, 1, kernel_size]."""
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2

    delta_f = 4.0 * half_width
    attenuation = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21.0) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0

    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    time_grid = (torch.arange(-half_size, half_size) + 0.5) if even else (torch.arange(kernel_size) - half_size)
    if cutoff == 0:
        filt = torch.zeros_like(time_grid)
    else:
        filt = 2.0 * cutoff * window * torch.sinc(2.0 * cutoff * time_grid)
        filt = filt / filt.sum()
    return filt.view(1, 1, kernel_size)


class LowPassFilter1d(nn.Module):
    """Anti-aliased Kaiser-sinc low-pass filter layer."""

    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        padding: bool = True,
        padding_mode: str = "replicate",
        kernel_size: int = 12,
    ):
        super().__init__()
        if cutoff < 0.0 or cutoff > 0.5:
            raise ValueError(f"LowPassFilter1d cutoff must be in [0, 0.5], got {cutoff}")
        self.kernel_size = kernel_size
        self.even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(self.even)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.padding = padding
        self.padding_mode = padding_mode
        self.register_buffer("filter", kaiser_sinc_filter1d(cutoff, half_width, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        if self.padding:
            x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        return F.conv1d(x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)


class UpSample1d(nn.Module):
    """Polyphase 1D sinc upsampler by integer ratio."""

    def __init__(self, ratio: int = 2, kernel_size: Optional[int] = None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (self.kernel_size - self.stride) // 2
        self.pad_right = self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2
        self.register_buffer(
            "filter",
            kaiser_sinc_filter1d(cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=self.kernel_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)
        end = x.shape[-1] - self.pad_right if self.pad_right > 0 else x.shape[-1]
        return x[..., self.pad_left : end]


class DownSample1d(nn.Module):
    """Anti-aliased 1D sinc downsampler by integer ratio."""

    def __init__(self, ratio: int = 2, kernel_size: Optional[int] = None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            stride=ratio,
            kernel_size=self.kernel_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lowpass(x)


class Activation1d(nn.Module):
    """Upsample -> periodic activation -> anti-aliased downsample block."""

    def __init__(
        self,
        activation: nn.Module,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
    ):
        super().__init__()
        self.up_ratio = up_ratio
        self.down_ratio = down_ratio
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(x)))


class Snake(nn.Module):
    """Periodic Snake activation: x + (1 / alpha) * sin^2(x * alpha)."""

    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True, alpha_logscale: bool = False):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        init = torch.zeros(in_features) if alpha_logscale else torch.ones(in_features)
        self.alpha = nn.Parameter(init * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.no_div_by_zero = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
        return x + (1.0 / (alpha + self.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)


class SnakeBeta(nn.Module):
    """Periodic SnakeBeta activation with decoupled frequency (alpha) and magnitude (beta)."""

    def __init__(self, in_features: int, alpha: float = 1.0, alpha_trainable: bool = True, alpha_logscale: bool = False):
        super().__init__()
        self.in_features = in_features
        self.alpha_logscale = alpha_logscale
        init = torch.zeros(in_features) if alpha_logscale else torch.ones(in_features)
        self.alpha = nn.Parameter(init.clone() * alpha)
        self.beta = nn.Parameter(init.clone() * alpha)
        self.alpha.requires_grad = alpha_trainable
        self.beta.requires_grad = alpha_trainable
        self.no_div_by_zero = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)
        return x + (1.0 / (beta + self.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)


class AMPBlock1(nn.Module):
    """Anti-Aliased Multi-Periodicity residual block (type 1)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: tuple[int, ...] | list[int] = (1, 3, 5),
        activation: str = "snakebeta",
        snake_logscale: bool = True,
    ):
        super().__init__()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.convs1 = nn.ModuleList(
                [
                    weight_norm(
                        nn.Conv1d(
                            channels,
                            channels,
                            kernel_size,
                            stride=1,
                            dilation=d,
                            padding=(kernel_size * d - d) // 2,
                        )
                    )
                    for d in dilation
                ]
            )
            self.convs2 = nn.ModuleList(
                [
                    weight_norm(
                        nn.Conv1d(
                            channels,
                            channels,
                            kernel_size,
                            stride=1,
                            dilation=1,
                            padding=(kernel_size - 1) // 2,
                        )
                    )
                    for _ in dilation
                ]
            )

        act_cls = SnakeBeta if activation == "snakebeta" else Snake
        self.activations = nn.ModuleList(
            [Activation1d(act_cls(channels, alpha_logscale=snake_logscale)) for _ in range(2 * len(dilation))]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, self.activations[::2], self.activations[1::2]):
            xt = c2(a2(c1(a1(x))))
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for layer in self.convs1:
            remove_weight_norm(layer)
        for layer in self.convs2:
            remove_weight_norm(layer)


class BigVGANGenerator(nn.Module):
    """Pure-PyTorch BigVGAN generator matching kiriyamaX/bigvgan_48khz_256band checkpoints."""

    def __init__(self, h: dict[str, Any], use_bias_at_final: bool = True):
        super().__init__()
        self.h = dict(h)
        upsample_rates = list(h["upsample_rates"])
        upsample_kernel_sizes = list(h["upsample_kernel_sizes"])
        upsample_initial_channel = int(h["upsample_initial_channel"])
        resblock_kernel_sizes = list(h["resblock_kernel_sizes"])
        resblock_dilation_sizes = [list(d) for d in h["resblock_dilation_sizes"]]
        num_mels = int(h["num_mels"])
        activation = str(h.get("activation", "snakebeta"))
        snake_logscale = bool(h.get("snake_logscale", True))
        self.use_tanh_at_final = bool(h.get("use_tanh_at_final", True))

        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.conv_pre = weight_norm(nn.Conv1d(num_mels, upsample_initial_channel, 7, 1, padding=3))
            self.ups = nn.ModuleList()
            for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
                c_in = upsample_initial_channel // (2**i)
                c_out = upsample_initial_channel // (2 ** (i + 1))
                self.ups.append(
                    nn.ModuleList(
                        [weight_norm(nn.ConvTranspose1d(c_in, c_out, k, u, padding=(k - u) // 2))]
                    )
                )

            self.resblocks = nn.ModuleList()
            ch = upsample_initial_channel
            for i in range(self.num_upsamples):
                ch = upsample_initial_channel // (2 ** (i + 1))
                for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                    self.resblocks.append(AMPBlock1(ch, k, d, activation=activation, snake_logscale=snake_logscale))

            act_cls = SnakeBeta if activation == "snakebeta" else Snake
            self.activation_post = Activation1d(act_cls(ch, alpha_logscale=snake_logscale))
            self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3, bias=use_bias_at_final))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            for up_layer in self.ups[i]:
                x = up_layer(x)
            xs: Optional[torch.Tensor] = None
            for j in range(self.num_kernels):
                r = self.resblocks[i * self.num_kernels + j](x)
                xs = r if xs is None else (xs + r)
            x = xs / self.num_kernels
        x = self.conv_post(self.activation_post(x))
        if self.use_tanh_at_final:
            return torch.tanh(x)
        return torch.clamp(x, min=-1.0, max=1.0)

    def remove_weight_norm(self) -> None:
        for group in self.ups:
            for layer in group:
                remove_weight_norm(layer)
        for block in self.resblocks:
            block.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)


_mel_basis_48k_cache: dict[tuple, torch.Tensor] = {}
_hann_window_48k_cache: dict[tuple, torch.Tensor] = {}


def bigvgan_mel_spectrogram(
    wav: torch.Tensor,
    n_fft: int = 2048,
    num_mels: int = 256,
    sampling_rate: int = 48000,
    hop_size: int = 480,
    win_size: int = 2048,
    fmin: float = 20.0,
    fmax: float = 24000.0,
) -> torch.Tensor:
    """Compute exact FlowHigh / BigVGAN-48k log-mel spectrogram [B, num_mels, T_frames] on any PyTorch device."""
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    dev = wav.device
    dev_str = str(dev)
    mb_key = (sampling_rate, n_fft, num_mels, float(fmin), float(fmax), dev_str)
    if mb_key not in _mel_basis_48k_cache:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mel = librosa.filters.mel(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)
        _mel_basis_48k_cache[mb_key] = torch.from_numpy(mel).float().to(dev)

    win_key = (win_size, dev_str)
    if win_key not in _hann_window_48k_cache:
        _hann_window_48k_cache[win_key] = torch.hann_window(win_size, periodic=True, device=dev)

    pad = (n_fft - hop_size) // 2
    y = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)

    dev_type = dev.type if dev.type in ("cuda", "xpu", "cpu") else "cpu"
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        stft = torch.stft(
            y.float(),
            n_fft,
            hop_length=hop_size,
            win_length=win_size,
            window=_hann_window_48k_cache[win_key],
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        mag = torch.sqrt(torch.view_as_real(stft).pow(2).sum(-1) + 1e-9)

    mel_spec = torch.matmul(_mel_basis_48k_cache[mb_key], mag)
    return torch.log(torch.clamp(mel_spec, min=1e-5))


class BigVGAN48kVocoder:
    """Universal 48 kHz BigVGAN neural vocoder with .safetensors fast cache and chunked OLA for long audio."""

    def __init__(self, device: torch.device | str = "cpu", cache_dir: str | Path = ".cache"):
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir)

        cdir = self.cache_dir / "nemo_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        st_path = cdir / "bigvgan_48k_wnremoved.safetensors"
        cfg_cache_path = cdir / "bigvgan_48k_cfg.json"

        h: Optional[dict[str, Any]] = None
        if st_path.exists() and cfg_cache_path.exists():
            try:
                h = json.loads(cfg_cache_path.read_text(encoding="utf-8"))
                sd = load_safetensors(str(st_path), device="cpu")
                gen = BigVGANGenerator(h, use_bias_at_final=("conv_post.bias" in sd))
                gen.remove_weight_norm()
                gen.load_state_dict(sd, strict=True)
                self.generator = gen.to(self.device).eval()
            except Exception:
                h = None

        if h is None:
            cfg_p = hf_hub_download(BIGVGAN_48K_REPO, BIGVGAN_48K_CFG)
            ckpt_p = hf_hub_download(BIGVGAN_48K_REPO, BIGVGAN_48K_CKPT)
            h = json.loads(Path(cfg_p).read_text(encoding="utf-8"))
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            sd = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
            gen = BigVGANGenerator(h, use_bias_at_final=("conv_post.bias" in sd))
            gen.load_state_dict(sd, strict=True)
            gen.remove_weight_norm()
            try:
                clean_sd = {k: v.detach().cpu().contiguous() for k, v in gen.state_dict().items() if torch.is_tensor(v)}
                save_safetensors(clean_sd, str(st_path))
                cfg_cache_path.write_text(json.dumps(h), encoding="utf-8")
            except Exception:
                pass
            self.generator = gen.to(self.device).eval()

        self.h = h
        self.sample_rate = int(h["sampling_rate"])
        self.hop_size = int(h["hop_size"])
        self.num_mels = int(h["num_mels"])

    @torch.inference_mode()
    def vocode(self, mel: torch.Tensor) -> tuple[np.ndarray, int]:
        """Vocode 256-band log-mel [B, 256, T] or [256, T] into native 48,000 Hz float32 waveform in [-1, 1]."""
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        mel = mel.to(self.device).float()
        total_frames = mel.shape[-1]

        if total_frames <= 2000:
            wav_t = self.generator(mel)[0, 0]
            wav_np = np.clip(wav_t.detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
            return wav_np, self.sample_rate

        # Chunk long clips in 1500-frame (15s) windows with 25-frame (0.25s) overlap-add crossfade for iGPU safety
        chunk_frames = 1500
        overlap_frames = 25
        step_frames = chunk_frames - overlap_frames
        ov_samples = overlap_frames * self.hop_size

        chunks: list[np.ndarray] = []
        pos = 0
        while pos < total_frames:
            end = min(pos + chunk_frames, total_frames)
            sub_wav = self.generator(mel[..., pos:end])[0, 0].detach().cpu().numpy().astype(np.float32)
            chunks.append(np.clip(sub_wav, -1.0, 1.0))
            if end >= total_frames:
                break
            pos += step_frames

        out = chunks[0]
        for nxt in chunks[1:]:
            ov = min(ov_samples, len(out), len(nxt))
            if ov > 0:
                fade = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                blended = out[-ov:] * (1.0 - fade) + nxt[:ov] * fade
                out = np.concatenate([out[:-ov], blended, nxt[ov:]])
            else:
                out = np.concatenate([out, nxt])

        return np.clip(out, -1.0, 1.0).astype(np.float32), self.sample_rate

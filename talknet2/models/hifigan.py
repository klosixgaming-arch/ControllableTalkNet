"""Vendored HiFi-GAN vocoder, device-agnostic Denoiser, discriminators, and fast super-resolution."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import AvgPool1d, Conv1d, Conv2d, ConvTranspose1d
from torch.nn.utils import remove_weight_norm, spectral_norm, weight_norm

from talknet2.models.features import ConvSTFT
from talknet2.models.hifigan_configs import HIFIGAN_CONFIGS

LRELU_SLOPE = 0.1
MAX_WAV_VALUE = 32768.0


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def init_weights(m: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    if m.__class__.__name__.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


_mel_basis_cache: dict[tuple, torch.Tensor] = {}
_hann_window_cache: dict[tuple, torch.Tensor] = {}


def mel_spectrogram(
    y: torch.Tensor,
    n_fft: int,
    num_mels: int,
    sampling_rate: int,
    hop_size: int,
    win_size: int,
    fmin: float,
    fmax: Optional[float],
    center: bool = False,
) -> torch.Tensor:
    """PyTorch 2.x / XPU / CUDA / CPU-safe HiFi-GAN mel_spectrogram."""
    dev_str = str(y.device)
    mb_key = (sampling_rate, n_fft, num_mels, fmin, fmax, dev_str)
    if mb_key not in _mel_basis_cache:
        mel = librosa.filters.mel(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)
        _mel_basis_cache[mb_key] = torch.from_numpy(mel).float().to(y.device)

    win_key = (win_size, dev_str)
    if win_key not in _hann_window_cache:
        _hann_window_cache[win_key] = torch.hann_window(win_size, device=y.device)

    pad = int((n_fft - hop_size) / 2)
    y = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)

    spec_c = torch.stft(
        y.float(),
        n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=_hann_window_cache[win_key],
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = torch.view_as_real(spec_c)
    spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    spec = torch.matmul(_mel_basis_cache[mb_key], spec)
    return torch.log(torch.clamp(spec, min=1e-5))


class ResBlock1(nn.Module):
    def __init__(self, h: AttrDict, channels: int, kernel_size: int = 3, dilation=(1, 3, 5)):
        super().__init__()
        self.h = h
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.convs1 = nn.ModuleList(
                [
                    weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d)))
                    for d in dilation
                ]
            )
            self.convs2 = nn.ModuleList(
                [
                    weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1)))
                    for _ in range(3)
                ]
            )
        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class ResBlock2(nn.Module):
    def __init__(self, h: AttrDict, channels: int, kernel_size: int = 3, dilation=(1, 3)):
        super().__init__()
        self.h = h
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.convs = nn.ModuleList(
                [
                    weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d)))
                    for d in dilation
                ]
            )
        self.convs.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for l in self.convs:
            remove_weight_norm(l)


class Generator(nn.Module):
    def __init__(self, h: AttrDict):
        super().__init__()
        self.h = h
        self.num_kernels = len(h.resblock_kernel_sizes)
        self.num_upsamples = len(h.upsample_rates)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.conv_pre = weight_norm(Conv1d(80, h.upsample_initial_channel, 7, 1, padding=3))
            resblock = ResBlock1 if str(h.resblock) == "1" else ResBlock2

            self.ups = nn.ModuleList()
            for i, (u, k) in enumerate(zip(h.upsample_rates, h.upsample_kernel_sizes)):
                self.ups.append(
                    weight_norm(
                        ConvTranspose1d(
                            h.upsample_initial_channel // (2 ** i),
                            h.upsample_initial_channel // (2 ** (i + 1)),
                            k,
                            u,
                            padding=(k - u) // 2,
                        )
                    )
                )

            self.resblocks = nn.ModuleList()
            ch = h.upsample_initial_channel
            for i in range(len(self.ups)):
                ch = h.upsample_initial_channel // (2 ** (i + 1))
                for k, d in zip(h.resblock_kernel_sizes, h.resblock_dilation_sizes):
                    self.resblocks.append(resblock(h, ch, k, d))

            self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                r = self.resblocks[i * self.num_kernels + j](x)
                xs = r if xs is None else (xs + r)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)


class DiscriminatorP(nn.Module):
    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3, use_spectral_norm: bool = False):
        super().__init__()
        self.period = period
        norm_f = spectral_norm if use_spectral_norm else weight_norm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.convs = nn.ModuleList(
                [
                    norm_f(Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
                    norm_f(Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
                    norm_f(Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
                    norm_f(Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
                    norm_f(Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(2, 0))),
                ]
            )
            self.conv_post = norm_f(Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t += n_pad
        x = x.view(b, c, t // self.period, self.period)
        for l in self.convs:
            x = F.leaky_relu(l(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorP(p) for p in (2, 3, 5, 7, 11)])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            r, fr = d(y)
            g, fg = d(y_hat)
            y_d_rs.append(r)
            fmap_rs.append(fr)
            y_d_gs.append(g)
            fmap_gs.append(fg)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(nn.Module):
    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        norm_f = spectral_norm if use_spectral_norm else weight_norm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.convs = nn.ModuleList(
                [
                    norm_f(Conv1d(1, 128, 15, 1, padding=7)),
                    norm_f(Conv1d(128, 128, 41, 2, groups=4, padding=20)),
                    norm_f(Conv1d(128, 256, 41, 2, groups=16, padding=20)),
                    norm_f(Conv1d(256, 512, 41, 4, groups=16, padding=20)),
                    norm_f(Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
                    norm_f(Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
                    norm_f(Conv1d(1024, 1024, 5, 1, padding=2)),
                ]
            )
            self.conv_post = norm_f(Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x: torch.Tensor):
        fmap = []
        for l in self.convs:
            x = F.leaky_relu(l(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorS(use_spectral_norm=True), DiscriminatorS(), DiscriminatorS()])
        self.meanpools = nn.ModuleList([AvgPool1d(4, 2, padding=2), AvgPool1d(4, 2, padding=2)])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for i, d in enumerate(self.discriminators):
            if i != 0:
                y = self.meanpools[i - 1](y)
                y_hat = self.meanpools[i - 1](y_hat)
            r, fr = d(y)
            g, fg = d(y_hat)
            y_d_rs.append(r)
            fmap_rs.append(fr)
            y_d_gs.append(g)
            fmap_gs.append(fg)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


def feature_loss(fmap_r, fmap_g) -> torch.Tensor:
    loss = torch.tensor(0.0, device=fmap_r[0][0].device)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl - gl))
    return loss * 2.0


def discriminator_loss(disc_real_outputs, disc_generated_outputs) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_real_outputs[0].device)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        loss = loss + torch.mean((1 - dr) ** 2) + torch.mean(dg ** 2)
    return loss


def generator_loss(disc_outputs) -> torch.Tensor:
    loss = torch.tensor(0.0, device=disc_outputs[0].device)
    for dg in disc_outputs:
        loss = loss + torch.mean((1 - dg) ** 2)
    return loss


class Denoiser(nn.Module):
    """Device-agnostic WaveGlow/HiFi-GAN bias denoiser (CUDA / XPU / ROCm / MPS / CPU)."""

    def __init__(
        self,
        hifigan: Generator,
        device: torch.device,
        filter_length: int = 1024,
        n_overlap: int = 4,
        win_length: int = 1024,
        mode: str = "normal",
    ):
        super().__init__()
        self.device = device
        self.stft = ConvSTFT(
            filter_length=filter_length,
            hop_length=int(filter_length // n_overlap),
            win_length=win_length,
        ).to(device)

        if mode == "zeros":
            mel_input = torch.zeros((1, 80, 88), device=device)
        elif mode == "normal":
            # Deterministic generator matching legacy torch.manual_seed(h.seed)
            mel_input = torch.randn((1, 80, 88), device="cpu").to(device)
        else:
            raise ValueError(f"Unsupported denoiser mode: {mode}")

        with torch.inference_mode():
            bias_audio = hifigan(mel_input).view(1, -1).float()
            bias_spec, _ = self.stft.transform(bias_audio)

        self.register_buffer("bias_spec", bias_spec[:, :, 0:1].contiguous())

    def forward(self, audio: torch.Tensor, strength: float = 35.0) -> torch.Tensor:
        audio_spec, audio_angles = self.stft.transform(audio.to(self.device).float())
        audio_spec_denoised = torch.clamp(audio_spec - self.bias_spec * strength, min=0.0)
        return self.stft.inverse(audio_spec_denoised, audio_angles)


class HiFiGANVocoder:
    """High-speed HiFi-GAN vocoder & super-resolution wrapper (fp32 for zero-artifact audio)."""

    def __init__(
        self,
        model_path: str | Path,
        conf_name_or_path: str | Path = "config_v1",
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.model_path = Path(model_path)

        if isinstance(conf_name_or_path, str) and conf_name_or_path in HIFIGAN_CONFIGS:
            cfg = dict(HIFIGAN_CONFIGS[conf_name_or_path])
        else:
            cfg_p = Path(conf_name_or_path)
            if cfg_p.exists():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            else:
                cfg = dict(HIFIGAN_CONFIGS["config_v1"])

        self.h = AttrDict(cfg)
        torch.manual_seed(int(self.h.seed))
        self.generator = Generator(self.h).to(self.device)
        ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
        sd = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
        self.generator.load_state_dict(sd)
        self.generator.eval()
        self.generator.remove_weight_norm()
        self.denoiser = Denoiser(self.generator, self.device, mode="normal")

        # Precompute superres FIR high-pass filter once
        if self.h.sampling_rate > 22050:
            self._sr_fir = scipy.signal.firwin(101, cutoff=10500, fs=self.h.sampling_rate, pass_zero=False)
        else:
            self._sr_fir = None

    @torch.inference_mode()
    def vocode(self, spect: torch.Tensor, denoise_strength: float = 35.0) -> tuple[np.ndarray, torch.Tensor]:
        """Vocode mel [1, 80, T] -> (float32 audio in [-1, 1], torch tensor in int16 scale)."""
        y_g_hat = self.generator(spect.to(self.device).float())
        audio = y_g_hat.squeeze() * MAX_WAV_VALUE
        if denoise_strength > 0:
            audio = self.denoiser(audio.view(1, -1), strength=denoise_strength)[:, 0]
        audio_f = (audio.detach().cpu().numpy().reshape(-1) / MAX_WAV_VALUE).astype(np.float32)
        return np.clip(audio_f, -1.0, 1.0), audio.detach().cpu()

    @torch.inference_mode()
    def superres(
        self,
        audio_float: np.ndarray,
        original_sr: int = 22050,
        denoise_strength: float = 35.0,
        sr_strength: float = 4.0,
    ) -> tuple[np.ndarray, int]:
        """Fast polyphase/GPU super-resolution (replaces slow CPU resampy)."""
        target_sr = int(self.h.sampling_rate)
        g = math.gcd(original_sr, target_sr)
        wave_up = scipy.signal.resample_poly(
            np.asarray(audio_float, dtype=np.float32), target_sr // g, original_sr // g
        ).astype(np.float32)

        wave_t = torch.from_numpy(wave_up).to(self.device)
        new_mel = mel_spectrogram(
            wave_t.unsqueeze(0),
            self.h.n_fft,
            self.h.num_mels,
            target_sr,
            self.h.hop_size,
            self.h.win_size,
            self.h.fmin,
            self.h.fmax,
        )
        y_g_hat2 = self.generator(new_mel)
        audio2 = y_g_hat2.squeeze() * MAX_WAV_VALUE
        if denoise_strength > 0:
            audio2 = self.denoiser(audio2.view(1, -1), strength=denoise_strength)[:, 0]

        audio2_f = (audio2.detach().cpu().numpy().reshape(-1) / MAX_WAV_VALUE).astype(np.float32)
        fir = self._sr_fir
        if fir is None:
            fir = scipy.signal.firwin(101, cutoff=10500, fs=target_sr, pass_zero=False)
        high = scipy.signal.lfilter(fir, [1.0], audio2_f) * float(sr_strength)

        y_padded = np.zeros_like(wave_up)
        n = min(len(wave_up), len(high))
        y_padded[:n] = high[:n]
        sr_mix = np.clip(wave_up + y_padded, -1.0, 1.0).astype(np.float32)
        return sr_mix, target_sr

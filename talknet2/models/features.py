"""Exact NeMo FilterbankFeatures / AudioToMelSpectrogramPreprocessor + ConvSTFT in plain PyTorch."""

from __future__ import annotations

import math
import warnings
from typing import Any, Optional

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import get_window

CONSTANT = 1e-5


def _pad_center(data: np.ndarray, size: int) -> np.ndarray:
    n = data.shape[-1]
    lpad = int((size - n) // 2)
    rpad = int(size - n - lpad)
    return np.pad(data, (lpad, rpad), mode="constant")


class ConvSTFT(nn.Module):
    """Exact replacement for legacy `torch_stft.STFT` (pure PyTorch, works on CUDA/XPU/ROCm/CPU)."""

    def __init__(
        self,
        filter_length: int = 1024,
        hop_length: int = 256,
        win_length: Optional[int] = None,
        window: Optional[str] = "hann",
        exact_pad: bool = False,
    ):
        super().__init__()
        self.filter_length = filter_length
        self.hop_length = hop_length
        self.win_length = win_length or filter_length
        self.window = window
        self.pad_amount = (filter_length - hop_length) // 2 if exact_pad else filter_length // 2

        scale = self.filter_length / self.hop_length
        fourier_basis = np.fft.fft(np.eye(self.filter_length))
        cutoff = self.filter_length // 2 + 1
        fourier_basis = np.vstack([np.real(fourier_basis[:cutoff, :]), np.imag(fourier_basis[:cutoff, :])])

        forward_basis = torch.tensor(fourier_basis[:, None, :], dtype=torch.float32)
        inverse_basis = torch.tensor(np.linalg.pinv(scale * fourier_basis).T[:, None, :], dtype=torch.float32)

        if window is not None:
            fft_window = get_window(window, self.win_length, fftbins=True)
            fft_window = _pad_center(fft_window, self.filter_length)
            fft_window_t = torch.from_numpy(fft_window).float()
            forward_basis *= fft_window_t
            inverse_basis *= fft_window_t

        self.register_buffer("forward_basis", forward_basis)
        self.register_buffer("inverse_basis", inverse_basis)

    def transform(self, input_data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_batches, num_samples = input_data.size(0), input_data.size(1)
        x = input_data.view(num_batches, 1, num_samples)
        x = F.pad(x.unsqueeze(1), (self.pad_amount, self.pad_amount, 0, 0), mode="reflect").squeeze(1)

        out = F.conv1d(x, self.forward_basis.to(device=x.device, dtype=x.dtype), stride=self.hop_length, padding=0)
        cutoff = self.filter_length // 2 + 1
        real = out[:, :cutoff, :]
        imag = out[:, cutoff:, :]
        magnitude = torch.sqrt(real.pow(2) + imag.pow(2))
        phase = torch.atan2(imag.detach(), real.detach())
        return magnitude, phase

    def inverse(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        recombined = torch.cat([magnitude * torch.cos(phase), magnitude * torch.sin(phase)], dim=1)
        inv = F.conv_transpose1d(
            recombined,
            self.inverse_basis.to(device=magnitude.device, dtype=magnitude.dtype),
            stride=self.hop_length,
            padding=0,
        )
        if self.window is not None:
            window_sum = librosa.filters.window_sumsquare(
                window=self.window,
                n_frames=magnitude.size(-1),
                hop_length=self.hop_length,
                win_length=self.win_length,
                n_fft=self.filter_length,
                dtype=np.float32,
            )
            nz = np.where(window_sum > librosa.util.tiny(window_sum))[0]
            ws = torch.from_numpy(window_sum).to(device=magnitude.device, dtype=magnitude.dtype)
            nz_t = torch.from_numpy(nz).to(device=magnitude.device)
            inv[..., nz_t] /= ws[nz_t]
            inv *= float(self.filter_length) / self.hop_length

        if self.pad_amount > 0:
            inv = inv[..., self.pad_amount : -self.pad_amount]
        return inv

    def forward(self, input_data: torch.Tensor) -> torch.Tensor:
        return self.transform(input_data)[0]


def normalize_batch(x: torch.Tensor, seq_len: torch.Tensor, normalize_type: Any) -> torch.Tensor:
    if normalize_type == "per_feature":
        x_mean = torch.zeros((seq_len.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
        x_std = torch.zeros((seq_len.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
        for i in range(x.shape[0]):
            L = int(seq_len[i].item())
            if L <= 1:
                raise ValueError("normalize_batch received length <= 1")
            x_mean[i, :] = x[i, :, :L].mean(dim=1)
            x_std[i, :] = x[i, :, :L].std(dim=1)
        x_std += CONSTANT
        return (x - x_mean.unsqueeze(2)) / x_std.unsqueeze(2)
    if normalize_type == "all_features":
        x_mean = torch.zeros(seq_len.shape, dtype=x.dtype, device=x.device)
        x_std = torch.zeros(seq_len.shape, dtype=x.dtype, device=x.device)
        for i in range(x.shape[0]):
            L = int(seq_len[i].item())
            x_mean[i] = x[i, :, :L].mean()
            x_std[i] = x[i, :, :L].std()
        x_std += CONSTANT
        return (x - x_mean.view(-1, 1, 1)) / x_std.view(-1, 1, 1)
    if isinstance(normalize_type, dict) and "fixed_mean" in normalize_type and "fixed_std" in normalize_type:
        x_mean = torch.tensor(normalize_type["fixed_mean"], device=x.device, dtype=x.dtype)
        x_std = torch.tensor(normalize_type["fixed_std"], device=x.device, dtype=x.dtype)
        return (x - x_mean.view(x.shape[0], x.shape[1], 1)) / x_std.view(x.shape[0], x.shape[1], 1)
    return x


def splice_frames(x: torch.Tensor, frame_splicing: int) -> torch.Tensor:
    seq = [x]
    for n in range(1, frame_splicing):
        seq.append(torch.cat([x[:, :, :n], x[:, :, n:]], dim=2))
    return torch.cat(seq, dim=1)


class FilterbankFeatures(nn.Module):
    """Exact NeMo FilterbankFeatures preserving buffer names (`fb`, `window`, `stft.forward_basis`)."""

    def __init__(
        self,
        sample_rate: int = 22050,
        n_window_size: int = 1024,
        n_window_stride: int = 256,
        window: Optional[str] = "hann",
        normalize: Any = "per_feature",
        n_fft: Optional[int] = None,
        preemph: Optional[float] = 0.97,
        nfilt: int = 80,
        lowfreq: float = 0,
        highfreq: Optional[float] = None,
        log: bool = True,
        log_zero_guard_type: str = "add",
        log_zero_guard_value: float | str = 2 ** -24,
        dither: float = CONSTANT,
        pad_to: int = 16,
        max_duration: float = 16.7,
        frame_splicing: int = 1,
        exact_pad: bool = False,
        stft_exact_pad: bool = False,
        stft_conv: bool = False,
        pad_value: float = 0.0,
        mag_power: float = 2.0,
        window_periodic: bool = False,
        stft_eps: float = 0.0,
    ):
        super().__init__()
        self.log_zero_guard_value = log_zero_guard_value
        self.log_zero_guard_type = log_zero_guard_type
        self.win_length = int(n_window_size)
        self.hop_length = int(n_window_stride)
        self.n_fft = int(n_fft) if n_fft else (2 ** math.ceil(math.log2(self.win_length)))
        self.stft_pad_amount = (self.n_fft - self.hop_length) // 2 if exact_pad else None
        self.stft_exact_pad = stft_exact_pad
        self.stft_conv = stft_conv
        self.stft_eps = float(stft_eps)

        if stft_conv:
            self.stft: Optional[ConvSTFT] = ConvSTFT(
                self.n_fft, self.hop_length, self.win_length, window, exact_pad=stft_exact_pad
            )
            self.register_buffer("window", None)
        else:
            self.stft = None
            torch_windows = {
                "hann": torch.hann_window,
                "hamming": torch.hamming_window,
                "blackman": torch.blackman_window,
                "bartlett": torch.bartlett_window,
                "none": None,
                None: None,
            }
            wfn = torch_windows.get(window)
            w = wfn(self.win_length, periodic=window_periodic) if wfn is not None else None
            self.register_buffer("window", w)

        self.normalize = normalize
        self.log = log
        self.dither = dither
        self.frame_splicing = frame_splicing
        self.nfilt = nfilt
        self.preemph = preemph
        self.pad_to = pad_to
        highfreq = highfreq or (sample_rate / 2)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fb_arr = librosa.filters.mel(sr=sample_rate, n_fft=self.n_fft, n_mels=nfilt, fmin=lowfreq, fmax=highfreq)
        fb = torch.tensor(fb_arr, dtype=torch.float32).unsqueeze(0)
        self.register_buffer("fb", fb)

        self.pad_value = pad_value
        self.mag_power = mag_power

    def _guard_value(self, x: torch.Tensor) -> float:
        if isinstance(self.log_zero_guard_value, str):
            if self.log_zero_guard_value == "tiny":
                return float(torch.finfo(x.dtype).tiny)
            if self.log_zero_guard_value == "eps":
                return float(torch.finfo(x.dtype).eps)
        return float(self.log_zero_guard_value)

    def get_seq_len(self, seq_len: torch.Tensor) -> torch.Tensor:
        if self.stft is not None:
            pad_amount = self.stft.pad_amount * 2
        else:
            pad_amount = self.stft_pad_amount * 2 if self.stft_pad_amount is not None else (self.n_fft // 2) * 2
        return torch.floor((seq_len + pad_amount - self.n_fft) / self.hop_length).to(dtype=torch.long) + 1

    @torch.no_grad()
    def forward(self, x: torch.Tensor, seq_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = self.get_seq_len(seq_len.float())

        if self.stft_pad_amount is not None:
            x = F.pad(x.unsqueeze(1), (self.stft_pad_amount, self.stft_pad_amount), "reflect").squeeze(1)

        if self.training and self.dither > 0:
            x = x + self.dither * torch.randn_like(x)

        if self.preemph is not None:
            x = torch.cat((x[:, 0].unsqueeze(1), x[:, 1:] - self.preemph * x[:, :-1]), dim=1)

        dev_type = x.device.type if x.device.type in ("cuda", "xpu", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            xf = x.float()
            if self.stft is not None:
                spec = self.stft(xf)
            else:
                win = self.window.to(device=xf.device, dtype=torch.float32) if self.window is not None else None
                stft_out = torch.stft(
                    xf,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    win_length=self.win_length,
                    center=(self.stft_pad_amount is None),
                    window=win,
                    return_complex=True,
                )
                spec = torch.view_as_real(stft_out)
                spec = torch.sqrt(spec.pow(2).sum(-1) + self.stft_eps) if self.stft_eps > 0 else torch.sqrt(spec.pow(2).sum(-1))

        if self.mag_power != 1.0:
            spec = spec.pow(self.mag_power)

        spec = torch.matmul(self.fb.to(device=spec.device, dtype=spec.dtype), spec)

        if self.log:
            g = self._guard_value(spec)
            if self.log_zero_guard_type == "add":
                spec = torch.log(spec + g)
            elif self.log_zero_guard_type == "clamp":
                spec = torch.log(torch.clamp(spec, min=g))

        if self.frame_splicing > 1:
            spec = splice_frames(spec, self.frame_splicing)

        if self.normalize:
            spec = normalize_batch(spec, seq_len, self.normalize)

        max_len = spec.size(-1)
        mask = torch.arange(max_len, device=spec.device).expand(spec.size(0), max_len) >= seq_len.unsqueeze(1)
        spec = spec.masked_fill(mask.unsqueeze(1), self.pad_value)

        if isinstance(self.pad_to, int) and self.pad_to > 0:
            pad_amt = spec.size(-1) % self.pad_to
            if pad_amt != 0:
                spec = F.pad(spec, (0, self.pad_to - pad_amt), value=self.pad_value)

        return spec, seq_len


class AudioToMelSpectrogramPreprocessor(nn.Module):
    """Exact NeMo AudioToMelSpectrogramPreprocessor wrapper (preserves `self.featurizer` keys)."""

    def __init__(
        self,
        sample_rate: int = 22050,
        window_size: float | bool = False,
        window_stride: float | bool = False,
        n_window_size: Optional[int] = 1024,
        n_window_stride: Optional[int] = 256,
        window: str = "hann",
        normalize: Any = None,
        n_fft: Optional[int] = 1024,
        preemph: Optional[float] = None,
        features: int = 80,
        lowfreq: float = 0,
        highfreq: Optional[float] = 8000,
        log: bool = True,
        log_zero_guard_type: str = "clamp",
        log_zero_guard_value: float = 1e-5,
        dither: float = 0.0,
        pad_to: int = 1,
        frame_splicing: int = 1,
        exact_pad: bool = False,
        stft_exact_pad: bool = False,
        stft_conv: bool = False,
        pad_value: float = -11.52,
        mag_power: float = 1.0,
        window_periodic: bool = False,
        stft_eps: float = 0.0,
        **_ignored: Any,
    ):
        super().__init__()
        self._sample_rate = sample_rate
        if window_size and not n_window_size:
            n_window_size = int(float(window_size) * sample_rate)
        if window_stride and not n_window_stride:
            n_window_stride = int(float(window_stride) * sample_rate)

        self.featurizer = FilterbankFeatures(
            sample_rate=sample_rate,
            n_window_size=int(n_window_size or 1024),
            n_window_stride=int(n_window_stride or 256),
            window=window,
            normalize=normalize,
            n_fft=n_fft,
            preemph=preemph,
            nfilt=features,
            lowfreq=lowfreq,
            highfreq=highfreq,
            log=log,
            log_zero_guard_type=log_zero_guard_type,
            log_zero_guard_value=log_zero_guard_value,
            dither=dither,
            pad_to=pad_to,
            frame_splicing=frame_splicing,
            exact_pad=exact_pad,
            stft_exact_pad=stft_exact_pad,
            stft_conv=stft_conv,
            pad_value=pad_value,
            mag_power=mag_power,
            window_periodic=window_periodic,
            stft_eps=stft_eps,
        )

    def forward(self, input_signal: torch.Tensor, length: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.featurizer(input_signal, length)

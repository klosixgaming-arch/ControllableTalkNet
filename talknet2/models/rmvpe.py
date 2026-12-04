"""Plain-PyTorch RMVPE vocal pitch extractor (device-agnostic: CUDA / Intel XPU / AMD ROCm / MPS / CPU)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from talknet2.audio.io import resample_audio

RMVPE_HF_REPO = "lj1995/VoiceConversionWebUI"
RMVPE_HF_FILE = "rmvpe.pt"


class BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int):
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (3, 3), (1, 1), (1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut: Optional[nn.Module] = nn.Conv2d(in_channels, out_channels, (1, 1))
            self.is_shortcut = True
        else:
            self.shortcut = None
            self.is_shortcut = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_shortcut and self.shortcut is not None:
            return self.conv(x) + self.shortcut(x)
        return self.conv(x) + x


class ResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Optional[tuple[int, int]],
        n_blocks: int = 1,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.conv = nn.ModuleList()
        self.conv.append(ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        self.pool = nn.AvgPool2d(kernel_size) if kernel_size is not None else None

    def forward(self, x: torch.Tensor):
        for block in self.conv:
            x = block(x)
        if self.pool is not None:
            return x, self.pool(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        for _ in range(n_encoders):
            self.layers.append(ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum))
            in_channels = out_channels
            out_channels *= 2
        self.out_channel = out_channels

    def forward(self, x: torch.Tensor):
        concat_tensors = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            concat_tensors.append(t)
        return x, concat_tensors


class Intermediate(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_inters: int, n_blocks: int, momentum: float = 0.01):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(n_inters - 1):
            self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        n_blocks: int = 1,
        momentum: float = 0.01,
    ):
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels, out_channels, (3, 3), stride, (1, 1), out_padding, bias=False
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x: torch.Tensor, concat_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat((x, concat_tensor), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_decoders: int,
        stride: tuple[int, int],
        n_blocks: int,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x: torch.Tensor, concat_tensors: list[torch.Tensor]) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, concat_tensors[-1 - i])
        return x


class DeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int],
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ):
        super().__init__()
        self.encoder = Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, concat_tensors = self.encoder(x)
        x = self.intermediate(x)
        x = self.decoder(x, concat_tensors)
        return x


class E2E(nn.Module):
    def __init__(
        self,
        n_blocks: int = 4,
        n_gru: int = 1,
        kernel_size: tuple[int, int] = (2, 2),
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ):
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        if n_gru:
            self.fc = nn.Sequential(
                BiGRU(3 * 128, 256, n_gru),
                nn.Linear(512, 360),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(3 * 128, 360),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        return self.fc(x)


class RMVPEMelSpectrogram(nn.Module):
    """Exact 16 kHz / 128-bin mel frontend for RMVPE (matches lj1995 rmvpe.pt)."""

    def __init__(
        self,
        n_mel_channels: int = 128,
        sampling_rate: int = 16000,
        win_length: int = 1024,
        hop_length: int = 160,
        n_fft: int = 1024,
        mel_fmin: float = 30.0,
        mel_fmax: float = 8000.0,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        mel_basis = librosa.filters.mel(
            sr=sampling_rate,
            n_fft=n_fft,
            n_mels=n_mel_channels,
            fmin=mel_fmin,
            fmax=mel_fmax,
            htk=True,
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float())
        self.register_buffer("hann_window", torch.hann_window(win_length))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # audio: [B, T] at 16 kHz
        spec_c = torch.stft(
            audio.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.hann_window.to(audio.device),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag = torch.sqrt(torch.view_as_real(spec_c).pow(2).sum(-1) + 1e-9)
        mel = torch.matmul(self.mel_basis.to(audio.device), mag)
        return torch.log(torch.clamp(mel, min=1e-5))


def find_or_download_rmvpe(cache_dir: str | Path, extra_dirs: Optional[list[Path]] = None) -> Path:
    assets_dir = Path(cache_dir) / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / RMVPE_HF_FILE
    if target.exists() and target.stat().st_size > 10_000_000:
        return target
    for d in extra_dirs or []:
        cand = Path(d) / RMVPE_HF_FILE
        if cand.exists() and cand.stat().st_size > 10_000_000:
            return cand
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(RMVPE_HF_REPO, RMVPE_HF_FILE, local_dir=str(assets_dir))
    return Path(downloaded)


class RMVPE:
    """High-speed, singing-grade vocal F0 estimator (shared by TalkNet and RVC)."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        device: torch.device | str = "cpu",
        cache_dir: str | Path = ".cache",
        extra_dirs: Optional[list[Path]] = None,
    ):
        self.device = torch.device(device)
        path = Path(model_path) if model_path else find_or_download_rmvpe(cache_dir, extra_dirs)
        self.model = E2E(4, 1, (2, 2))
        sd = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()
        self.mel_extractor = RMVPEMelSpectrogram().to(self.device).eval()

        # Cents mapping for 360 pitch bins (20 cents per bin starting at 1997.3794 cents)
        cents_mapping = 20.0 * np.arange(360, dtype=np.float32) + 1997.3794084376191
        self.cents_mapping = np.pad(cents_mapping, (4, 4))

    @torch.inference_mode()
    def infer_from_audio_16k(
        self, audio_16k: np.ndarray, thred: float = 0.03
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (f0_hz, f0_unthresholded_hz, confidence) at 10ms (100 Hz) frame rate."""
        audio = torch.from_numpy(np.asarray(audio_16k, dtype=np.float32)).unsqueeze(0).to(self.device)
        mel = self.mel_extractor(audio)  # [1, 128, T]
        n_frames = mel.shape[-1]
        n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if n_pad > 0:
            mel = F.pad(mel, (0, n_pad), mode="constant")
        hidden = self.model(mel).squeeze(0)[:n_frames].detach().cpu().numpy()  # [T, 360]

        center = np.argmax(hidden, axis=1)
        salience = np.pad(hidden, ((0, 0), (4, 4)))
        conf = np.max(hidden, axis=1).astype(np.float32)

        idx = center[:, None] + np.arange(9)[None, :]
        sal_win = np.take_along_axis(salience, idx, axis=1)
        cents_win = self.cents_mapping[idx]
        denom = np.sum(sal_win, axis=1)
        cents_pred = np.sum(sal_win * cents_win, axis=1) / np.maximum(denom, 1e-8)

        f0_raw = (10.0 * (2.0 ** (cents_pred / 1200.0))).astype(np.float32)
        f0 = f0_raw.copy()
        f0[conf < thred] = 0.0
        return f0, f0_raw, conf

    def infer_from_audio(
        self, audio: np.ndarray, sr: int, thred: float = 0.03
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        audio_16k = resample_audio(audio, sr, 16000) if sr != 16000 else np.asarray(audio, dtype=np.float32)
        return self.infer_from_audio_16k(audio_16k, thred=thred)

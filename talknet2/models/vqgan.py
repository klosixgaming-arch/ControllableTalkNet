"""Vendored VQGAN spectrogram reconstructor (`srec`) - runs on GPU/XPU/ROCm/CPU with zero taming-transformers dependency."""

from __future__ import annotations

import hashlib
import math
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from einops import rearrange
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors


def _swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _norm(in_channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class Upsample(nn.Module):
    def __init__(self, in_channels: int, with_conv: bool):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x) if self.with_conv else x


class Downsample(nn.Module):
    def __init__(self, in_channels: int, with_conv: bool):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.with_conv:
            x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
            return self.conv(x)
        return F.avg_pool2d(x, kernel_size=2, stride=2)


class ResnetBlock(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: Optional[int] = None,
        conv_shortcut: bool = False,
        dropout: float = 0.0,
        temb_channels: int = 0,
    ):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = _norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if temb_channels > 0:
            self.temb_proj = nn.Linear(temb_channels, out_channels)
        self.norm2 = _norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
            else:
                self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor, temb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(_swish(self.norm1(x)))
        if temb is not None:
            h = h + self.temb_proj(_swish(temb))[:, :, None, None]
        h = self.conv2(self.dropout(_swish(self.norm2(h))))
        if self.in_channels != self.out_channels:
            x = self.conv_shortcut(x) if self.use_conv_shortcut else self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.norm = _norm(in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_ = self.norm(x)
        q, k, v = self.q(h_), self.k(h_), self.v(h_)
        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w).permute(0, 2, 1)
        k = k.reshape(b, c, h * w)
        w_ = F.softmax(torch.bmm(q, k) * (int(c) ** -0.5), dim=2)
        v = v.reshape(b, c, h * w)
        h_ = torch.bmm(v, w_.permute(0, 2, 1)).reshape(b, c, h, w)
        return x + self.proj_out(h_)


class Encoder(nn.Module):
    def __init__(
        self,
        *,
        ch: int,
        out_ch: int,
        ch_mult=(1, 1, 2, 4),
        num_res_blocks: int = 2,
        attn_resolutions=(32,),
        dropout: float = 0.0,
        resamp_with_conv: bool = True,
        in_channels: int = 1,
        resolution: int = 240,
        z_channels: int = 256,
        double_z: bool = False,
        **_ignored: Any,
    ):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels

        self.conv_in = nn.Conv2d(in_channels, self.ch, kernel_size=3, stride=1, padding=1)
        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()
        block_in = ch
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out, temb_channels=0, dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in, temb_channels=0, dropout=dropout)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in, temb_channels=0, dropout=dropout)

        self.norm_out = _norm(block_in)
        self.conv_out = nn.Conv2d(block_in, 2 * z_channels if double_z else z_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], None)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(hs[-1], None)), None)
        return self.conv_out(_swish(self.norm_out(h)))


class Decoder(nn.Module):
    def __init__(
        self,
        *,
        ch: int,
        out_ch: int,
        ch_mult=(1, 1, 2, 4),
        num_res_blocks: int = 2,
        attn_resolutions=(32,),
        dropout: float = 0.0,
        resamp_with_conv: bool = True,
        in_channels: int = 1,
        resolution: int = 240,
        z_channels: int = 256,
        give_pre_end: bool = False,
        **_ignored: Any,
    ):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.give_pre_end = give_pre_end

        block_in = ch * ch_mult[self.num_resolutions - 1]
        curr_res = resolution // (2 ** (self.num_resolutions - 1))
        self.conv_in = nn.Conv2d(z_channels, block_in, kernel_size=3, stride=1, padding=1)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in, temb_channels=0, dropout=dropout)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in, temb_channels=0, dropout=dropout)

        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(ResnetBlock(in_channels=block_in, out_channels=block_out, temb_channels=0, dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res *= 2
            self.up.insert(0, up)

        self.norm_out = _norm(block_in)
        self.conv_out = nn.Conv2d(block_in, out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h, None)), None)
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h, None)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)
        if self.give_pre_end:
            return h
        return self.conv_out(_swish(self.norm_out(h)))


class VectorQuantizer2(nn.Module):
    def __init__(self, n_e: int, e_dim: int, beta: float = 0.25, legacy: bool = True):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.legacy = legacy
        self.remap = None
        self.sane_index_shape = False
        self.embedding = nn.Embedding(n_e, e_dim)

    def forward(self, z: torch.Tensor):
        z = rearrange(z, "b c h w -> b h w c").contiguous()
        z_flat = z.view(-1, self.e_dim)
        d = (
            torch.sum(z_flat ** 2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight ** 2, dim=1)
            - 2.0 * torch.matmul(z_flat, self.embedding.weight.t())
        )
        indices = torch.argmin(d, dim=1)
        z_q = self.embedding(indices).view(z.shape)
        z_q = z + (z_q - z).detach()
        z_q = rearrange(z_q, "b h w c -> b c h w").contiguous()
        return z_q, torch.tensor(0.0, device=z.device), (None, None, indices)


class DummyLoss(nn.Module):
    pass


class VQModel(nn.Module):
    def __init__(self, ddconfig: dict[str, Any], n_embed: int = 1024, embed_dim: int = 256):
        super().__init__()
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quantize = VectorQuantizer2(n_embed, embed_dim, beta=0.25)
        self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

    def encode(self, x: torch.Tensor):
        h = self.quant_conv(self.encoder(x))
        return self.quantize(h)

    def decode(self, quant: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(quant))


# Safe unpickler that remaps legacy taming-transformers pickled VQModel objects without installing taming/lightning
_TAMING_CLASS_MAP: dict[tuple[str, str], Any] = {
    ("taming.models.vqgan", "VQModel"): VQModel,
    ("taming.modules.diffusionmodules.model", "Encoder"): Encoder,
    ("taming.modules.diffusionmodules.model", "Decoder"): Decoder,
    ("taming.modules.diffusionmodules.model", "ResnetBlock"): ResnetBlock,
    ("taming.modules.diffusionmodules.model", "AttnBlock"): AttnBlock,
    ("taming.modules.diffusionmodules.model", "Downsample"): Downsample,
    ("taming.modules.diffusionmodules.model", "Upsample"): Upsample,
    ("taming.modules.vqvae.quantize", "VectorQuantizer2"): VectorQuantizer2,
    ("taming.modules.losses.vqperceptual", "DummyLoss"): DummyLoss,
}


class _TamingRemapUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _TAMING_CLASS_MAP:
            return _TAMING_CLASS_MAP[(module, name)]
        return super().find_class(module, name)


class _TamingPickleModule:
    Unpickler = _TamingRemapUnpickler
    load = staticmethod(pickle.load)
    loads = staticmethod(pickle.loads)


DEFAULT_VQGAN_DDCONFIG: dict[str, Any] = {
    "double_z": False,
    "z_channels": 256,
    "resolution": 240,
    "in_channels": 1,
    "out_ch": 1,
    "ch": 128,
    "ch_mult": [1, 1, 2, 4],
    "num_res_blocks": 2,
    "attn_resolutions": [32],
    "dropout": 0.0,
}


def load_vqgan(
    ckpt_path: str | Path,
    config_path: Optional[str | Path] = None,
    device: torch.device | str = "cpu",
    cache_dir: Optional[str | Path] = None,
) -> tuple[VQModel, int]:
    """Load legacy pickled vqgan32_universal_57000.ckpt -> clean VQModel on target GPU/XPU/CPU."""
    ckpt_path = Path(ckpt_path)
    dev = torch.device(device)

    ddconfig = dict(DEFAULT_VQGAN_DDCONFIG)
    n_embed, embed_dim = 1024, 256
    if config_path and Path(config_path).exists():
        raw_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        params = raw_cfg.get("model", {}).get("params", {})
        ddconfig = params.get("ddconfig", ddconfig)
        n_embed = int(params.get("n_embed", n_embed))
        embed_dim = int(params.get("embed_dim", embed_dim))

    resolution = int(ddconfig.get("resolution", 240))
    model = VQModel(ddconfig=ddconfig, n_embed=n_embed, embed_dim=embed_dim)

    st_path: Optional[Path] = None
    if cache_dir is not None:
        cdir = Path(cache_dir) / "vqgan_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        st = ckpt_path.stat()
        fp = hashlib.sha256(f"{ckpt_path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:16]
        st_path = cdir / f"vqgan_{fp}.safetensors"

    if st_path is not None and st_path.exists():
        sd = load_safetensors(str(st_path), device="cpu")
        model.load_state_dict(sd, strict=False)
    else:
        obj = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
            pickle_module=_TamingPickleModule,
        )
        if isinstance(obj, nn.Module):
            sd = {k: v.detach().cpu().contiguous() for k, v in obj.state_dict().items() if not k.startswith("loss.")}
        elif isinstance(obj, dict) and "state_dict" in obj:
            sd = {
                k: v.detach().cpu().contiguous()
                for k, v in obj["state_dict"].items()
                if not k.startswith("loss.")
            }
        else:
            sd = {k: v.detach().cpu().contiguous() for k, v in obj.items() if torch.is_tensor(v)}
        model.load_state_dict(sd, strict=False)
        if st_path is not None:
            try:
                save_safetensors(sd, str(st_path))
            except Exception:
                pass

    return model.to(dev).eval(), resolution


class SpectrogramReconstructor:
    """GPU/XPU-accelerated `srec` ("Reduce metallic noise") preserving exact original frequency mixing."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: torch.device | str = "cpu",
        config_path: Optional[str | Path] = None,
        cache_dir: Optional[str | Path] = None,
    ):
        self.device = torch.device(device)
        self.vqgan, self.resolution = load_vqgan(ckpt_path, config_path, self.device, cache_dir)
        self.blur = self._make_gaussian_conv(19, 8.0).to(self.device)

    @staticmethod
    def _make_gaussian_conv(kernel_size: int = 19, sigma: float = 8.0) -> nn.Conv2d:
        x_coord = torch.arange(kernel_size, dtype=torch.float32)
        x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
        xy_grid = torch.stack([x_grid, x_grid.t()], dim=-1)
        mean = (kernel_size - 1) / 2.0
        var = sigma ** 2
        kernel = (1.0 / (2.0 * math.pi * var)) * torch.exp(-torch.sum((xy_grid - mean) ** 2, dim=-1) / (2.0 * var))
        kernel = (kernel / kernel.sum()).view(1, 1, kernel_size, kernel_size)
        conv = nn.Conv2d(1, 1, kernel_size=kernel_size, groups=1, bias=False)
        conv.weight.data.copy_(kernel)
        conv.weight.requires_grad_(False)
        return conv

    def _low_high_pass(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = 19 // 2
        low = self.blur(F.pad(x, (k, k, k, k), mode="reflect"))
        high = low * (-0.5) + x * 0.5
        return low, high

    @torch.inference_mode()
    def reconstruct(self, spect: torch.Tensor) -> torch.Tensor:
        """Reconstruct TalkNet mel [1, 80, T] on GPU/XPU -> [1, 80, T]."""
        x = spect.to(self.device).float()
        x = (x + 11.512925) / 6.907755 - 1.0
        if x.shape[1] != self.resolution:
            x = F.interpolate(x.permute(0, 2, 1), size=self.resolution, mode="linear").permute(0, 2, 1)
        x = x.unsqueeze(1)  # [B, 1, 240, T]

        x_low, _ = self._low_high_pass(x)

        z, _, _ = self.vqgan.encode(x)
        y = self.vqgan.decode(z)
        if x.shape[3] != y.shape[3]:
            if x.shape[3] < 32:
                y = x
            else:
                tail = x[:, :, :, -32:]
                ztail, _, _ = self.vqgan.encode(tail)
                tailrec = self.vqgan.decode(ztail)
                y = torch.cat((y, tailrec[:, :, :, -(x.shape[3] - y.shape[3]) :]), dim=3)

        _, y_high = self._low_high_pass(y)
        mix = x_low + y_high * 2.0
        out = (mix.squeeze(1) + 1.0) * 6.907755 - 11.512925
        if out.shape[1] != 80:
            out = F.interpolate(out.permute(0, 2, 1), size=80, mode="linear").permute(0, 2, 1)
        return out

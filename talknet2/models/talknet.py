"""Plain-PyTorch TalkNet 2 (Durs, Pitch, Spect, Singer) + .nemo loader/exporter + .safetensors cache."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import tarfile
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from talknet2.models.features import AudioToMelSpectrogramPreprocessor
from talknet2.models.jasper import ConvASREncoder
from talknet2.models.vocab import BaseVocab, make_vocab


def get_mask_from_lengths(lengths: torch.Tensor) -> torch.Tensor:
    max_len = int(torch.max(lengths).item())
    ids = torch.arange(0, max_len, device=lengths.device, dtype=lengths.dtype)
    return ids < lengths.unsqueeze(1)


def interleave(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Interleave blank tensor x (len N+1) with token tensor y (len N) -> len 2N+1."""
    xy = torch.stack([x[:-1], y], dim=1).view(-1)
    return F.pad(xy, pad=[0, 1], value=int(x[-1].item()) if x.numel() else 0)


def merge_tensors(
    tensors: list[torch.Tensor], dim: int = 0, value: int | float = 0, dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    tensors = [t if isinstance(t, torch.Tensor) else torch.tensor(t) for t in tensors]
    dim = dim if dim != -1 else len(tensors[0].shape) - 1
    out_dtype = tensors[0].dtype if dtype is None else dtype
    max_len = max(t.shape[dim] for t in tensors)
    padded = []
    for t in tensors:
        pad = [0] * (2 * len(t.shape))
        pad[-2 * dim - 1] = max_len - t.shape[dim]
        padded.append(F.pad(t, pad=pad, value=value))
    return torch.stack(padded).to(dtype=out_dtype)


def repeat_merge(x: torch.Tensor, reps: torch.Tensor, pad: int) -> torch.Tensor:
    return merge_tensors(
        [torch.repeat_interleave(text1, durs1) for text1, durs1 in zip(x, reps)],
        value=pad,
        dtype=x.dtype,
    )


class GaussianEmbedding(nn.Module):
    """Exact NeMo TalkNet GaussianEmbedding (works on CUDA/XPU/MPS/CPU)."""

    EPS = 1e-6

    def __init__(self, vocab: BaseVocab, d_emb: int, sigma_c: float = 2.0, merge_blanks: bool = False):
        super().__init__()
        self.embed = nn.Embedding(len(vocab.labels), d_emb)
        self.pad = vocab.pad
        self.sigma_c = sigma_c
        self.merge_blanks = merge_blanks

    def forward(self, text: torch.Tensor, durs: torch.Tensor) -> torch.Tensor:
        text = F.pad(text, [0, 2, 0, 0], value=self.pad)
        durs = F.pad(durs, [0, 2, 0, 0], value=0)

        repeats = repeat_merge(text, durs, self.pad)
        total_time = repeats.shape[-1]

        # Centroids [B, T, N]
        c = (durs.float() / 2.0) + F.pad(torch.cumsum(durs, dim=-1)[:, :-1], [1, 0, 0, 0], value=0).float()
        c = c.unsqueeze(1).expand(-1, total_time, -1)

        # Sigmas [B, T, N]
        sigmas = (durs.float() / self.sigma_c).unsqueeze(1).expand(-1, total_time, -1) + self.EPS

        # Times [B, T, N]
        t = torch.arange(total_time, device=c.device, dtype=torch.float32).view(1, -1, 1) + 0.5
        t = t.expand(durs.shape[0], -1, durs.shape[-1])

        ns = slice(1, None, 2) if self.merge_blanks else slice(None)

        # Direct closed-form Normal PDF (avoids torch.distributions overhead and stays XPU/ONNX-friendly)
        var = sigmas * sigmas
        log_scale = torch.log(sigmas)
        log_prob = -((t - c) ** 2) / (2.0 * var) - log_scale - 0.5 * math.log(2.0 * math.pi)
        w = torch.exp(log_prob)[:, :, ns].clone()

        pad_mask = (text == self.pad)[:, ns].unsqueeze(1).expand(-1, total_time, -1)
        w = w.masked_fill(pad_mask, 0.0)
        w = w / (w.sum(-1, keepdim=True) + self.EPS)

        rep_pad = (repeats == self.pad).unsqueeze(-1).expand(-1, -1, text[:, ns].size(1)).clone()
        w = w.masked_fill(rep_pad, 0.0)
        rep_pad[:, :, :-1] = False
        w = w.masked_fill(rep_pad, 1.0)

        emb = self.embed(text)[:, ns, :]
        return torch.bmm(w.to(emb.dtype), emb)


class MaskedInstanceNorm1d(nn.Module):
    """Exact NeMo MaskedInstanceNorm1d."""

    MAX_CNT = 1e5

    def __init__(self, d_channel: int, unbiased: bool = True, affine: bool = False):
        super().__init__()
        self.d_channel = d_channel
        self.unbiased = unbiased
        self.affine = affine
        if self.affine:
            self.register_parameter("gamma", nn.Parameter(torch.ones(d_channel, dtype=torch.float32)))
            self.register_parameter("beta", nn.Parameter(torch.zeros(d_channel, dtype=torch.float32)))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        mask = x_mask.unsqueeze(1).to(dtype=x.dtype, device=x.device)
        cnt = mask.sum(dim=-1, keepdim=True)
        cnt_mu = cnt.clamp(1.0, self.MAX_CNT)
        mu = (x * mask).sum(dim=-1, keepdim=True) / cnt_mu

        sigma = (x - mu) ** 2
        cnt_sigma = (cnt - int(self.unbiased)).clamp(1.0, self.MAX_CNT)
        sigma = (sigma * mask).sum(dim=-1, keepdim=True) / cnt_sigma
        sigma = (sigma + 1e-8).sqrt()

        y = (x - mu) / sigma
        if self.affine:
            y = y * self.gamma.view(1, -1, 1) + self.beta.view(1, -1, 1)
        return y


class StyleResidual(nn.Module):
    def __init__(self, d_channel: int, d_style: int, kernel_size: int = 1):
        super().__init__()
        self.rs = nn.Conv1d(
            in_channels=d_style,
            out_channels=d_channel,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return x + self.rs(s)


def _vocab_from_cfg(cfg: dict[str, Any]) -> BaseVocab:
    vcfg = cfg.get("train_ds", {}).get("dataset", {}).get("vocab", {})
    if not vcfg:
        vcfg = {"notation": "phonemes", "punct": True, "spaces": True, "stresses": False, "add_blank_at": "last"}
    return make_vocab(**vcfg)


def _encoder_from_cfg(model_cfg: dict[str, Any]) -> ConvASREncoder:
    params = {k: v for k, v in model_cfg.items() if k != "_target_"}
    return ConvASREncoder(**params)


def _preprocessor_from_cfg(prep_cfg: Optional[dict[str, Any]]) -> AudioToMelSpectrogramPreprocessor:
    if not prep_cfg:
        return AudioToMelSpectrogramPreprocessor()
    params = {k: v for k, v in prep_cfg.items() if k != "_target_"}
    return AudioToMelSpectrogramPreprocessor(**params)


class TalkNetDurs(nn.Module):
    """Plain-PyTorch TalkNetDursModel."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.vocab = _vocab_from_cfg(cfg)
        self.embed = nn.Embedding(len(self.vocab.labels), cfg["d_char"])
        self.model = _encoder_from_cfg(cfg["model"])
        d_out = cfg["model"]["jasper"][-1]["filters"]
        self.proj = nn.Conv1d(d_out, 1, kernel_size=1)

    def forward(self, text: torch.Tensor, text_len: torch.Tensor) -> torch.Tensor:
        x = self.embed(text).transpose(1, 2)
        y, _ = self.model(x, text_len)
        return self.proj(y).squeeze(1)

    @staticmethod
    def compute_loss(true_durs: torch.Tensor, text_len: torch.Tensor, pred_durs: torch.Tensor) -> torch.Tensor:
        loss = F.mse_loss(pred_durs, (true_durs + 1).float().log(), reduction="none")
        mask = get_mask_from_lengths(text_len).float()
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)


class TalkNetPitch(nn.Module):
    """Plain-PyTorch TalkNetPitchModel."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.vocab = _vocab_from_cfg(cfg)
        self.embed = GaussianEmbedding(self.vocab, cfg["d_char"])
        self.model = _encoder_from_cfg(cfg["model"])
        d_out = cfg["model"]["jasper"][-1]["filters"]
        self.sil_proj = nn.Conv1d(d_out, 1, kernel_size=1)
        self.body_proj = nn.Conv1d(d_out, 1, kernel_size=1)
        self.f0_mean = float(cfg.get("f0_mean", 200.0))
        self.f0_std = float(cfg.get("f0_std", 50.0))

    def forward(self, text: torch.Tensor, text_len: torch.Tensor, durs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed(text, durs).transpose(1, 2)
        x_len = durs.sum(-1)
        y, _ = self.model(x, x_len)
        return self.sil_proj(y).squeeze(1), self.body_proj(y).squeeze(1)

    def compute_loss(
        self,
        true_f0: torch.Tensor,
        f0_mask: torch.Tensor,
        pred_f0_sil: torch.Tensor,
        pred_f0_body: torch.Tensor,
    ) -> torch.Tensor:
        sil_mask = true_f0 < 1e-5
        sil_loss = F.binary_cross_entropy_with_logits(pred_f0_sil, sil_mask.float(), reduction="none")
        sil_loss = (sil_loss * f0_mask.float()).sum() / f0_mask.float().sum().clamp(min=1.0)

        body_mask = (~sil_mask) & f0_mask.bool()
        body_mse = F.mse_loss(pred_f0_body, (true_f0 - self.f0_mean) / max(self.f0_std, 1e-5), reduction="none")
        body_loss = (body_mse * body_mask.float()).sum() / body_mask.float().sum().clamp(min=1.0)
        return sil_loss + body_loss


class TalkNetSpect(nn.Module):
    """Plain-PyTorch TalkNetSpectModel (speaking + reference transfer, 22.05 kHz or native 48 kHz)."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.vocab = _vocab_from_cfg(cfg)
        self.blanking = bool(cfg.get("train_ds", {}).get("dataset", {}).get("blanking", True))
        prep_cfg = cfg.get("preprocessor") or {}
        self.sample_rate = int(prep_cfg.get("sample_rate", 22050))
        self.hop_length = int(prep_cfg.get("n_window_stride", 256))
        self.n_mels = int(cfg.get("n_mels", prep_cfg.get("features", 80)))
        self.preprocessor = _preprocessor_from_cfg(prep_cfg or None)
        self.embed = GaussianEmbedding(self.vocab, cfg["d_char"])
        self.norm_f0 = MaskedInstanceNorm1d(1)
        self.res_f0 = StyleResidual(cfg["d_char"], 1, kernel_size=3)
        self.model = _encoder_from_cfg(cfg["model"])
        d_out = cfg["model"]["jasper"][-1]["filters"]
        self.proj = nn.Conv1d(d_out, self.n_mels, kernel_size=1)
        self._durs_model: Optional[TalkNetDurs] = None
        self._pitch_model: Optional[TalkNetPitch] = None

    @property
    def frame_rate_hz(self) -> float:
        return float(self.sample_rate) / float(self.hop_length)

    @property
    def is_48k(self) -> bool:
        return self.sample_rate >= 44100 and self.n_mels == 256

    def attach_predictors(self, durs_model: Optional[TalkNetDurs], pitch_model: Optional[TalkNetPitch]) -> None:
        self._durs_model = durs_model
        self._pitch_model = pitch_model

    def _prepare_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if not self.blanking:
            return tokens
        blanked = [
            interleave(
                torch.full((len(t) + 1,), self.vocab.blank, dtype=torch.long, device=t.device),
                t.long(),
            )
            for t in tokens
        ]
        return merge_tensors(blanked, value=self.vocab.pad, dtype=torch.long)

    def forward(self, text: torch.Tensor, text_len: torch.Tensor, durs: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        x = self.embed(text, durs).transpose(1, 2)
        x_len = durs.sum(-1)
        f0_c = f0.clone().float()
        f0_mask = f0_c > 0.0
        f0_n = self.norm_f0(f0_c.unsqueeze(1), f0_mask)
        f0_n = f0_n.masked_fill(~f0_mask.unsqueeze(1), 0.0)
        x = self.res_f0(x, f0_n.to(x.dtype))
        y, _ = self.model(x, x_len)
        return self.proj(y)

    @staticmethod
    def compute_loss(
        true_mel: torch.Tensor,
        mel_len: torch.Tensor,
        pred_mel: torch.Tensor,
        l1_weight: float = 0.0,
    ) -> torch.Tensor:
        # Match time dimensions if off by 1 frame
        t_min = min(pred_mel.shape[-1], true_mel.shape[-1])
        p = pred_mel[..., :t_min]
        t = true_mel[..., :t_min]
        mse = F.mse_loss(p, t, reduction="none").mean(dim=-2)
        if l1_weight > 0.0:
            l1 = F.l1_loss(p, t, reduction="none").mean(dim=-2)
            loss = (1.0 - float(l1_weight)) * mse + float(l1_weight) * l1
        else:
            loss = mse
        mask = get_mask_from_lengths(mel_len.clamp(max=t_min)).float()
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)

    def force_spectrogram(
        self, tokens: torch.Tensor, durs: torch.Tensor, f0: torch.Tensor
    ) -> torch.Tensor:
        tokens = self._prepare_tokens(tokens)
        text_len = torch.tensor([tokens.shape[-1]], dtype=torch.long, device=tokens.device)
        if tokens.shape[-1] != durs.shape[-1]:
            raise ValueError(f"Token length ({tokens.shape[-1]}) != duration length ({durs.shape[-1]})")
        # Ensure f0 length matches total duration frames (durs.sum)
        target_frames = int(durs.sum().item())
        if f0.shape[-1] < target_frames:
            f0 = F.pad(f0, (0, target_frames - f0.shape[-1]), value=0.0)
        elif f0.shape[-1] > target_frames:
            f0 = f0[:, :target_frames]
        return self(tokens, text_len, durs, f0)

    def generate_spectrogram(
        self,
        tokens: torch.Tensor,
        speed: float = 1.0,
        pitch_shift_semitones: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict durations + F0 + mel without reference audio (`dra` mode). Returns (mel, durs, f0)."""
        if self._durs_model is None or self._pitch_model is None:
            raise RuntimeError("This model does not include TalkNetDurs and TalkNetPitch predictors.")
        tokens = self._prepare_tokens(tokens)
        text_len = torch.tensor([tokens.shape[-1]], dtype=torch.long, device=tokens.device)
        durs = self._durs_model(tokens, text_len)
        durs = durs.exp() - 1.0
        durs = torch.clamp(durs, min=0.0)
        if speed > 0 and speed != 1.0:
            durs = durs / float(speed)
        durs = durs.round().long()
        # Prevent degenerate zero total duration
        if int(durs.sum().item()) < 2:
            durs = torch.clamp(durs, min=1)

        f0_sil, f0_body = self._pitch_model(tokens, text_len, durs)
        sil_mask = f0_sil.sigmoid() > 0.5
        f0 = f0_body * self._pitch_model.f0_std + self._pitch_model.f0_mean
        f0 = ((~sil_mask).float() * f0).clamp(min=0.0)
        if pitch_shift_semitones != 0.0:
            factor = 2.0 ** (pitch_shift_semitones / 12.0)
            f0 = torch.where(f0 > 0.0, f0 * factor, f0)

        mel = self(tokens, text_len, durs, f0)
        return mel, durs, f0


class TalkNetSinger(TalkNetSpect):
    """Plain-PyTorch TalkNetSingerModel (adds GPU-native cyclical chroma f0_sin / f0_cos channels)."""

    def forward(self, text: torch.Tensor, text_len: torch.Tensor, durs: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        x = self.embed(text, durs).transpose(1, 2)
        x_len = durs.sum(-1)

        f0_c = f0.clone().float()
        f0_mask = f0_c > 0.0
        # Exact match to SortAnon TalkNetSingerModel: sin/cos(9.06472 * log(0.0363636 * f0)) with 0 where unvoiced
        safe_arg = 9.06472 * torch.log(torch.clamp(0.0363636 * f0_c, min=1e-12))
        f0_sin = torch.where(f0_mask, torch.sin(safe_arg), torch.zeros_like(f0_c))
        f0_cos = torch.where(f0_mask, torch.cos(safe_arg), torch.zeros_like(f0_c))
        f0_note = torch.stack((f0_sin, f0_cos), dim=1).to(x.dtype)

        f0_n = self.norm_f0(f0_c.unsqueeze(1), f0_mask)
        f0_n = f0_n.masked_fill(~f0_mask.unsqueeze(1), 0.0)
        x = self.res_f0(x, f0_n.to(x.dtype))
        x = torch.cat((x, f0_note), dim=1)
        y, _ = self.model(x, x_len)
        return self.proj(y)


# ---------------------------------------------------------------------------
# .nemo archive loader + .safetensors fast cache + .nemo exporter
# ---------------------------------------------------------------------------


def _file_fingerprint(path: Path) -> str:
    st = path.stat()
    key = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def inspect_nemo_config(nemo_path: str | Path) -> dict[str, Any]:
    """Read ONLY model_config.yaml from a .nemo tar archive without deserializing model_weights.ckpt."""
    nemo_path = Path(nemo_path)
    with tarfile.open(nemo_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.name.lstrip("./") == "model_config.yaml":
                raw = tf.extractfile(member)
                assert raw is not None
                return yaml.safe_load(raw.read().decode("utf-8"))
    raise ValueError(f"Invalid .nemo archive (missing model_config.yaml): {nemo_path}")


def read_nemo_archive(nemo_path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Read model_config.yaml and model_weights.ckpt directly from a .nemo tar archive in memory."""
    nemo_path = Path(nemo_path)
    cfg: Optional[dict[str, Any]] = None
    state_dict: Optional[dict[str, torch.Tensor]] = None

    with tarfile.open(nemo_path, "r:*") as tf:
        for member in tf.getmembers():
            name = member.name.lstrip("./")
            if name == "model_config.yaml":
                raw = tf.extractfile(member)
                assert raw is not None
                cfg = yaml.safe_load(raw.read().decode("utf-8"))
            elif name == "model_weights.ckpt":
                raw = tf.extractfile(member)
                assert raw is not None
                buf = io.BytesIO(raw.read())
                state_dict = torch.load(buf, map_location="cpu", weights_only=False)

    if cfg is None or state_dict is None:
        raise ValueError(f"Invalid .nemo archive (missing config or weights): {nemo_path}")
    return cfg, state_dict


def _detect_talknet_class(cfg: dict[str, Any], nemo_path: Path) -> type[nn.Module]:
    target = str(cfg.get("target", ""))
    fname = nemo_path.name.lower()
    if "singer" in target.lower() or "singer" in fname:
        return TalkNetSinger
    if "durs" in target.lower() or "durs" in fname:
        return TalkNetDurs
    if "pitch" in target.lower() or "pitch" in fname:
        return TalkNetPitch
    # Auto-detect singer by feat_in == d_char + 2
    if int(cfg.get("model", {}).get("feat_in", 0)) == int(cfg.get("d_char", 128)) + 2:
        return TalkNetSinger
    return TalkNetSpect


def load_talknet_nemo(
    nemo_path: str | Path,
    device: torch.device | str = "cpu",
    cache_dir: Optional[str | Path] = None,
    force_class: Optional[type[nn.Module]] = None,
) -> nn.Module:
    """Load any TalkNet .nemo file with transparent .safetensors caching (zero NeMo dependency)."""
    nemo_path = Path(nemo_path)
    dev = torch.device(device)

    cfg: Optional[dict[str, Any]] = None
    state_dict: Optional[dict[str, torch.Tensor]] = None

    if cache_dir is not None:
        cdir = Path(cache_dir) / "nemo_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        fp = _file_fingerprint(nemo_path)
        st_path = cdir / f"{nemo_path.stem}_{fp}.safetensors"
        cfg_path = cdir / f"{nemo_path.stem}_{fp}.json"
        if st_path.exists() and cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                state_dict = load_safetensors(str(st_path), device="cpu")
            except Exception:
                cfg, state_dict = None, None

        if cfg is None or state_dict is None:
            cfg, state_dict = read_nemo_archive(nemo_path)
            try:
                # Save clean contiguous tensors to safetensors for ms-level subsequent loads
                clean_sd = {k: v.detach().cpu().contiguous() for k, v in state_dict.items() if torch.is_tensor(v)}
                save_safetensors(clean_sd, str(st_path))
                cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            except Exception:
                pass
    else:
        cfg, state_dict = read_nemo_archive(nemo_path)

    cls = force_class or _detect_talknet_class(cfg, nemo_path)
    model = cls(cfg)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # Filter harmless preprocessor buffers that might not be in older ckpts
    real_missing = [k for k in missing if not k.startswith("preprocessor.")]
    real_unexpected = [k for k in unexpected if not k.startswith("preprocessor.")]
    if real_missing or real_unexpected:
        raise RuntimeError(
            f"State dict mismatch loading {nemo_path.name} as {cls.__name__}: "
            f"missing={real_missing[:5]}, unexpected={real_unexpected[:5]}"
        )
    return model.to(dev).eval()


def save_talknet_nemo(model: nn.Module, cfg: dict[str, Any], out_path: str | Path) -> Path:
    """Atomically export a trained plain-PyTorch TalkNet model to a legacy-compatible .nemo tar archive."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".nemo.tmp")

    # Ensure we do not embed attached _durs_model / _pitch_model weights into TalkNetSpect.nemo
    raw_sd = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if not k.startswith("_durs_model.") and not k.startswith("_pitch_model.")
    }

    cfg_bytes = yaml.safe_dump(cfg, sort_keys=False).encode("utf-8")
    weights_buf = io.BytesIO()
    torch.save(raw_sd, weights_buf)
    weights_bytes = weights_buf.getvalue()

    with open(tmp_path, "wb") as f:
        with tarfile.open(fileobj=f, mode="w") as tf:
            ti_cfg = tarfile.TarInfo(name="./model_config.yaml")
            ti_cfg.size = len(cfg_bytes)
            tf.addfile(ti_cfg, io.BytesIO(cfg_bytes))

            ti_w = tarfile.TarInfo(name="./model_weights.ckpt")
            ti_w.size = len(weights_bytes)
            tf.addfile(ti_w, io.BytesIO(weights_bytes))
        f.flush()
        os.fsync(f.fileno())

    tmp_path.replace(out_path)
    return out_path

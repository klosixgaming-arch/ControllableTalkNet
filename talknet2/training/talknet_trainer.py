"""Plain-PyTorch TalkNet / TalkNetSinger trainer (CUDA/XPU/ROCm/CPU) exporting 100% legacy-compatible .nemo."""

from __future__ import annotations

import copy
import json
import os
import shutil
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from talknet2.audio.io import load_audio, resample_audio
from talknet2.audio.pitch import PitchExtractor
from talknet2.device import autocast_ctx, empty_cache, get_system_info, supports_bf16
from talknet2.model_manager import SHARED_DRIVE_IDS, ModelManager
from talknet2.models.aligner import QuartzNetAligner, load_aligner, rescale_durations
from talknet2.models.talknet import (
    TalkNetDurs,
    TalkNetPitch,
    TalkNetSinger,
    TalkNetSpect,
    interleave,
    load_talknet_nemo,
    merge_tensors,
    read_nemo_archive,
    save_talknet_nemo,
)
from talknet2.models.vocab import ArpabetTextParser
from talknet2.training.dataset_prep import DatasetClip, DatasetProject, _is_hallucination_text


@dataclass
class TalkNetTrainConfig:
    mode: str = "talknet_and_rvc"  # talknet_and_rvc | singer_and_rvc | rvc_only | talknet_only | singer_only | voxcpm2_lora | seedvc_v1_f0 | voxcpm2_and_seedvc
    preset: str = "standard"  # quick | standard | best | custom
    talknet_sample_rate: int = 22050  # 22050 (Clean Pretrained + 48k NovaSR/RVC) | 48000 (Native BigVGAN-48k)
    durs_epochs: int = 0
    pitch_epochs: int = 0
    spect_epochs: int = 0
    batch_size: int = 0  # 0 = auto-safe for Intel Arc XPU / NVIDIA / AMD / CPU
    learning_rate: float = 5e-4
    min_learning_rate: float = 1e-5
    warmstart_voice_id: Optional[str] = None  # optional existing local voice to fine-tune from!
    freeze_lower_blocks: int = 0  # freeze lower N Jasper blocks + phoneme embeddings from pretrain to preserve consonants
    rvc_sample_rate: int = 48000
    rvc_epochs: int = 0
    rvc_batch_size: int = 0  # 0 = auto-safe
    rvc_pretrain: str = "titan"
    voxcpm2_rank: int = 64
    voxcpm2_steps: int = 0  # 0 = preset
    voxcpm2_lr: float = 6e-5
    voxcpm2_auto_tags: bool = True
    seedvc_steps: int = 0  # 0 = preset
    resume: bool = False
    auto_stop: bool = True
    early_stop_patience: int = 0  # 0 = use preset convergence patience
    train_device: Optional[str] = None


PRESETS: dict[str, dict[str, int]] = {
    "quick": {
        "durs_epochs": 40,
        "pitch_epochs": 80,
        "spect_epochs": 120,
        "rvc_epochs": 100,
        "patience": 25,
        "rvc_patience": 35,
        "voxcpm2_steps": 300,
        "seedvc_steps": 600,
    },
    "standard": {
        "durs_epochs": 80,
        "pitch_epochs": 160,
        "spect_epochs": 300,
        "rvc_epochs": 250,
        "patience": 60,
        "rvc_patience": 60,
        "voxcpm2_steps": 500,
        "seedvc_steps": 1200,
    },
    "best": {
        "durs_epochs": 120,
        "pitch_epochs": 250,
        "spect_epochs": 450,
        "rvc_epochs": 500,
        "patience": 100,
        "rvc_patience": 100,
        "voxcpm2_steps": 700,
        "seedvc_steps": 1800,
    },
}


# Default NeMo-compatible configs when training from scratch without pretrained zip
def _default_durs_cfg() -> dict[str, Any]:
    return {
        "d_char": 128,
        "dropout": 0.1,
        "separable": True,
        "train_ds": {
            "dataset": {
                "blanking": True,
                "vocab": {"notation": "phonemes", "punct": True, "spaces": True, "stresses": False, "add_blank_at": "last"},
            }
        },
        "model": {
            "feat_in": 128,
            "activation": "relu",
            "conv_mask": True,
            "jasper": [
                {"filters": 256, "repeat": 1, "kernel": [3], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True},
                {"filters": 256, "repeat": 5, "kernel": [5], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [7], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [9], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [11], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [13], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 512, "repeat": 1, "kernel": [1], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True},
            ],
        },
        "target": "nemo.collections.tts.models.talknet.TalkNetDursModel",
    }


def _default_pitch_cfg(f0_mean: float, f0_std: float) -> dict[str, Any]:
    cfg = copy.deepcopy(_default_durs_cfg())
    cfg["f0_mean"] = float(f0_mean)
    cfg["f0_std"] = float(f0_std)
    cfg["target"] = "nemo.collections.tts.models.talknet.TalkNetPitchModel"
    return cfg


def _default_spect_cfg(is_singer: bool = False, sample_rate: int = 22050) -> dict[str, Any]:
    is_48k = int(sample_rate) >= 44100
    if is_48k:
        prep_cfg: dict[str, Any] = {
            "dither": 0.0,
            "features": 256,
            "frame_splicing": 1,
            "highfreq": 24000,
            "log": True,
            "log_zero_guard_type": "clamp",
            "log_zero_guard_value": 1e-5,
            "lowfreq": 20,
            "mag_power": 1.0,
            "n_fft": 2048,
            "n_window_size": 2048,
            "window_size": False,
            "n_window_stride": 480,
            "window_stride": False,
            "normalize": None,
            "pad_to": 1,
            "pad_value": -11.512925,
            "preemph": None,
            "sample_rate": 48000,
            "exact_pad": True,
            "window_periodic": True,
            "stft_eps": 1e-9,
            "stft_conv": False,
            "window": "hann",
        }
    else:
        prep_cfg = {
            "dither": 0.0,
            "features": 80,
            "frame_splicing": 1,
            "highfreq": 8000,
            "log": True,
            "log_zero_guard_type": "clamp",
            "log_zero_guard_value": 1e-5,
            "lowfreq": 0,
            "mag_power": 1.0,
            "n_fft": 1024,
            "n_window_size": 1024,
            "window_size": False,
            "n_window_stride": 256,
            "window_stride": False,
            "normalize": None,
            "pad_to": 1,
            "pad_value": -11.52,
            "preemph": None,
            "sample_rate": 22050,
            "stft_conv": False,
            "window": "hann",
        }

    return {
        "d_char": 128,
        "n_mels": 256 if is_48k else 80,
        "vocoder_type": "bigvgan_48k" if is_48k else "hifigan",
        "dropout": 0.1,
        "separable": True,
        "train_ds": {
            "dataset": {
                "blanking": True,
                "vocab": {"notation": "phonemes", "punct": True, "spaces": True, "stresses": False, "add_blank_at": "last"},
            }
        },
        "preprocessor": prep_cfg,
        "model": {
            "feat_in": 130 if is_singer else 128,
            "activation": "relu",
            "conv_mask": True,
            "jasper": [
                {"filters": 256, "repeat": 3, "kernel": [3], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True},
                {"filters": 256, "repeat": 5, "kernel": [5], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [7], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [9], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [13], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [15], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 256, "repeat": 5, "kernel": [17], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 512, "repeat": 5, "kernel": [21], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 512, "repeat": 5, "kernel": [23], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 512, "repeat": 5, "kernel": [25], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True, "separable": True, "se": True, "se_reduction_ratio": 8},
                {"filters": 1024, "repeat": 1, "kernel": [1], "stride": [1], "dilation": [1], "dropout": 0.1, "residual": True},
            ],
        },
        "target": (
            "core.talknet_singer.TalkNetSingerModel"
            if is_singer
            else "nemo.collections.tts.models.talknet.TalkNetSpectModel"
        ),
    }


def _find_warmstart_dir(
    model_manager: ModelManager,
    cache_dir: Path,
    warmstart_voice_id: Optional[str] = None,
) -> Optional[Path]:
    """Locate warm-start .nemo files: explicit voice, cached pretrained base, or any existing local voice."""
    if warmstart_voice_id:
        v = model_manager.get_voice(warmstart_voice_id)
        if v is not None:
            return Path(v.path)

    pre_dir = cache_dir / "assets" / "talknet_pretrained"
    if (pre_dir / "talknet_spect.nemo").exists() or (pre_dir / "TalkNetSpect.nemo").exists():
        return pre_dir

    # Try downloading TalkNet_Pretrained.zip once via gdown
    try:
        import gdown

        pre_dir.mkdir(parents=True, exist_ok=True)
        zp = pre_dir / "TalkNet_Pretrained.zip"
        gdown.download(f"https://drive.google.com/uc?id={SHARED_DRIVE_IDS['talknet_pretrained_zip']}", str(zp), quiet=True)
        if zp.exists() and zp.stat().st_size > 1_000_000:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(pre_dir)
            zp.unlink(missing_ok=True)
            return pre_dir
    except Exception:
        pass

    # Fallback: warm-start from the first available local TalkNet voice (much faster than random init!)
    voices = model_manager.list_voices(include_remote_legacy=False)
    for v in voices:
        if v.has_pitch_pred:
            return Path(v.path)
    return Path(voices[0].path) if voices else None


class _TalkNetDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]], blank_id: int, pad_id: int, use_precomputed_mel: bool = False):
        self.samples = samples
        self.blank_id = blank_id
        self.pad_id = pad_id
        self.use_precomputed_mel = use_precomputed_mel

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        if self.use_precomputed_mel and "mel" in s:
            feat = s["mel"]
            feat_len = int(s["mel_len"])
        else:
            feat = torch.from_numpy(s["audio"]).float()
            feat_len = len(feat)
        toks = torch.tensor(s["tokens"], dtype=torch.long)
        blanked = interleave(torch.full((len(toks) + 1,), self.blank_id, dtype=torch.long), toks)
        durs = torch.from_numpy(s["durs"]).long()
        f0 = torch.from_numpy(s["f0"]).float()
        # Match f0 length to durs.sum()
        tot = int(durs.sum().item())
        if len(f0) < tot:
            f0 = F.pad(f0, (0, tot - len(f0)))
        elif len(f0) > tot:
            f0 = f0[:tot]
        return feat, feat_len, blanked, len(blanked), durs, f0


def _make_collate(pad_id: int, mel_pad_value: float = -11.512925, precomputed_mel: bool = False):
    def collate(batch):
        feats, feat_lens, texts, text_lens, durs, f0s = zip(*batch)
        if precomputed_mel:
            feat_t = merge_tensors(list(feats), dim=-1, value=float(mel_pad_value), dtype=torch.float32)
        else:
            feat_t = merge_tensors(list(feats), value=0.0, dtype=torch.float32)
        feat_len_t = torch.tensor(feat_lens, dtype=torch.long)
        text_t = merge_tensors(list(texts), value=pad_id, dtype=torch.long)
        text_len_t = torch.tensor(text_lens, dtype=torch.long)
        durs_t = merge_tensors(list(durs), value=0, dtype=torch.long)
        f0_t = merge_tensors(list(f0s), value=0.0, dtype=torch.float32)
        max_f0 = f0_t.shape[-1]
        f0_lens = torch.tensor([len(x) for x in f0s], dtype=torch.long)
        f0_mask = torch.arange(max_f0).unsqueeze(0) < f0_lens.unsqueeze(1)
        return feat_t, feat_len_t, text_t, text_len_t, durs_t, f0_t, f0_mask

    return collate


def _find_nemo_file(folder: Optional[Path], *names: str) -> Optional[Path]:
    if folder is None or not folder.exists():
        return None
    for n in names:
        cand = folder / n
        if cand.exists():
            return cand
        for m in folder.rglob(n):
            return m
    return None


def _split_train_val(samples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hold out an evenly spaced validation slice (~12%, max 24) when dataset >= 150 clips."""
    if len(samples) < 150:
        return samples, []
    n_val = max(2, min(24, int(round(len(samples) * 0.12))))
    step = max(1, len(samples) // n_val)
    val_indices = set(list(range(step // 2, len(samples), step))[:n_val])
    train_s = [s for i, s in enumerate(samples) if i not in val_indices]
    val_s = [s for i, s in enumerate(samples) if i in val_indices]
    return train_s, val_s


def _warmstart_spect_model(
    spect_model: TalkNetSpect,
    src_sd: dict[str, torch.Tensor],
    want_singer: bool,
) -> tuple[int, int]:
    """Copy compatible pretrained encoder/embedding weights cleanly (handling 128 -> 130 Singer chroma input)."""
    own = spect_model.state_dict()
    compat: dict[str, torch.Tensor] = {}
    partial_cnt = 0

    for k, v in src_sd.items():
        if k.startswith("preprocessor.") or k not in own:
            continue
        if own[k].shape == v.shape:
            compat[k] = v
        elif want_singer and k.startswith("model.encoder.0.") and len(own[k].shape) == len(v.shape):
            diff_axes = [ax for ax, (a, b) in enumerate(zip(own[k].shape, v.shape)) if a != b]
            if len(diff_axes) == 1 and own[k].shape[diff_axes[0]] == 130 and v.shape[diff_axes[0]] == 128:
                t_new = torch.zeros_like(own[k])
                ax = diff_axes[0]
                if ax == 0:
                    t_new[:128] = v
                elif ax == 1:
                    t_new[:, :128] = v
                compat[k] = t_new
                partial_cnt += 1

    spect_model.load_state_dict(compat, strict=False)
    return len(compat), partial_cnt


def _run_train_loop(
    model: nn.Module,
    dl: DataLoader,
    epochs: int,
    lr: float,
    min_lr: float,
    device: torch.device,
    step_fn: Callable[[nn.Module, tuple], torch.Tensor],
    stage_name: str,
    progress_cb: Optional[Callable[[dict], None]],
    cancel_event: Optional[threading.Event],
    val_dl: Optional[DataLoader] = None,
    param_groups: Optional[list[dict[str, Any]]] = None,
    auto_stop: bool = True,
    patience: int = 60,
    min_epochs: int = 20,
    eval_every: int = 5,
    freeze_bn: bool = False,
    frozen_modules: Optional[list[nn.Module]] = None,
    stop_early_event: Optional[threading.Event] = None,
    weight_decay: float = 1e-6,
) -> bool:
    """Train model with optional val split, plateau LR schedule, early stopping, and best-checkpoint restore."""
    model.to(device)

    def _set_train_mode() -> None:
        if freeze_bn:
            model.eval()
        else:
            model.train()
            if frozen_modules:
                for fm in frozen_modules:
                    fm.eval()

    _set_train_mode()

    if param_groups is not None:
        opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    has_val = val_dl is not None and len(val_dl.dataset) > 0
    eval_stride = max(1, eval_every if epochs >= 40 else 1)
    if has_val:
        plat_patience = max(3, (patience // eval_stride) // 3)
        sched: Any = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=plat_patience, min_lr=min_lr
        )
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=min_lr)

    cur_bs = int(dl.batch_size or 8)
    best_loss = float("inf")
    best_epoch = 1
    best_sd: Optional[dict[str, torch.Tensor]] = None
    ema_loss: Optional[float] = None
    stopped_early = False

    def _eval_validation() -> float:
        was_train = model.training
        model.eval()
        v_tot, v_n = 0.0, 0
        with torch.no_grad():
            for vbatch in val_dl:  # type: ignore[union-attr]
                vloss = step_fn(model, vbatch)
                if not (torch.isnan(vloss) or torch.isinf(vloss)):
                    v_tot += float(vloss.item())
                    v_n += 1
        if was_train and not freeze_bn:
            _set_train_mode()
        return v_tot / max(v_n, 1)

    for epoch in range(1, epochs + 1):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user")
        if stop_early_event and stop_early_event.is_set():
            stopped_early = True
            if progress_cb:
                progress_cb(
                    {
                        "stage": stage_name,
                        "message": f"{stage_name}: Stop Early requested; restoring best checkpoint (epoch {best_epoch}).",
                    }
                )
            break

        _set_train_mode()

        total_loss = 0.0
        n_b = 0
        for batch in dl:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Training cancelled by user")
            try:
                opt.zero_grad(set_to_none=True)
                loss = step_fn(model, batch)
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                total_loss += float(loss.item())
                n_b += 1
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    opt.zero_grad(set_to_none=True)
                    empty_cache(device)
                    if cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        dl = DataLoader(dl.dataset, batch_size=cur_bs, shuffle=True, collate_fn=dl.collate_fn)
                    if progress_cb:
                        progress_cb(
                            {
                                "stage": stage_name,
                                "message": f"{stage_name} OOM caught; lowered batch size to {cur_bs} and cleared cache.",
                            }
                        )
                    continue
                raise

        avg_loss = total_loss / max(n_b, 1)
        val_loss: Optional[float] = None
        if has_val and (epoch == 1 or epoch % eval_stride == 0 or epoch == epochs):
            val_loss = _eval_validation()
            sched.step(val_loss)
            if val_loss < best_loss - 1e-4 or best_sd is None:
                best_loss = val_loss
                best_epoch = epoch
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif not has_val:
            sched.step()
            ema_loss = avg_loss if ema_loss is None else (0.8 * ema_loss + 0.2 * avg_loss)
            if epochs >= 5 and n_b > 0 and (ema_loss < best_loss - 1e-4 or best_sd is None):
                best_loss = ema_loss
                best_epoch = epoch
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        cur_lr = float(opt.param_groups[0]["lr"])
        no_improve = max(0, epoch - best_epoch) if (has_val or best_sd is not None) else 0

        if progress_cb:
            val_part = f" | val={val_loss:.4f}" if val_loss is not None else ""
            best_part = f" | best={best_loss:.4f}@{best_epoch}" if best_sd is not None else ""
            msg = f"{stage_name} Ep {epoch}/{epochs} | loss={avg_loss:.4f}{val_part}{best_part} | lr={cur_lr:.2e}"
            progress_cb(
                {
                    "stage": stage_name,
                    "message": msg,
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "progress": epoch / max(epochs, 1),
                    "loss": round(avg_loss, 5),
                    "val_loss": round(val_loss, 5) if val_loss is not None else None,
                    "best_loss": round(best_loss, 5) if best_sd is not None else None,
                    "best_epoch": best_epoch if best_sd is not None else None,
                    "lr": cur_lr,
                    "patience": no_improve if (has_val or best_sd is not None) else None,
                    "max_patience": patience if (auto_stop and (has_val or epochs >= 40)) else None,
                }
            )

        min_stop_ep = min_epochs if has_val else max(min_epochs, int(epochs * 0.65))
        if auto_stop and (has_val or epochs >= 40) and epoch >= min_stop_ep and no_improve >= patience:
            if progress_cb:
                metric_lbl = f"val={best_loss:.4f}" if has_val else f"smooth_loss={best_loss:.4f}"
                progress_cb(
                    {
                        "stage": stage_name,
                        "message": f"{stage_name} converged! Best {metric_lbl} at epoch {best_epoch}. Restoring best weights.",
                    }
                )
            break

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    return stopped_early


def _resolve_batch_sizes(
    train_cfg: TalkNetTrainConfig,
    n_clips: int,
    dev: torch.device,
) -> tuple[int, int]:
    """Compute safe hardware-aware batch sizes when batch_size/rvc_batch_size <= 0 (Auto)."""
    sys_info = get_system_info(dev)
    mem_gb = float(sys_info.get("active_memory_gb") or 0.0)
    is_shared = bool(sys_info.get("is_shared_memory", False))
    backend = str(sys_info.get("active_backend", "cpu"))

    if int(train_cfg.batch_size) <= 0:
        if backend == "cpu" or mem_gb < 8.0:
            bs = 4
        elif is_shared or mem_gb < 16.0 or n_clips < 120:
            # Cap at 8 on small datasets so each epoch takes more optimizer steps
            bs = 8
        else:
            bs = 16
    else:
        bs = int(train_cfg.batch_size)

    if int(train_cfg.rvc_batch_size) <= 0:
        if backend == "cpu" or mem_gb < 8.0:
            rvc_bs = 2
        elif is_shared or mem_gb < 16.0:
            rvc_bs = 4
        elif mem_gb >= 20.0:
            rvc_bs = 8
        else:
            rvc_bs = 6
    else:
        rvc_bs = int(train_cfg.rvc_batch_size)

    n_safe = max(1, int(n_clips))
    return max(1, min(bs, n_safe)), max(1, min(rvc_bs, n_safe))


def _preflight_check(
    clips: list[DatasetClip],
    train_cfg: TalkNetTrainConfig,
    output_models_dir: Path,
) -> None:
    """Validate disk space, clips, and transcripts upfront with clear user-friendly errors."""
    output_models_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(output_models_dir).free
    if free_bytes < 500 * 1024 * 1024:
        free_mb = round(free_bytes / (1024 * 1024))
        raise RuntimeError(f"Only {free_mb} MB free disk space on model drive; at least 500 MB is needed to train safely.")

    if not clips:
        raise RuntimeError("No enabled clips in dataset project. Upload and auto-slice audio (or use 1-Click Auto-Train) first.")

    needs_transcripts = train_cfg.mode in (
        "talknet_and_rvc",
        "singer_and_rvc",
        "talknet_only",
        "singer_only",
        "voxcpm2_lora",
        "voxcpm2_and_seedvc",
    )
    if needs_transcripts:
        valid_clips = [c for c in clips if c.text.strip()]
        if not valid_clips:
            raise RuntimeError(
                "This training mode needs transcripts. Click Auto-Transcribe in Step 2 (or use 1-Click Auto-Train), "
                "or switch mode to 'RVC v2 Only' or 'Seed-VC V1 F0' if you don't have transcripts."
            )


def _prepare_spect_model(
    warm_dir: Optional[Path],
    target_talknet_sr: int,
    want_mels: int,
    want_singer: bool,
) -> tuple[TalkNetSpect, dict[str, Any], bool, Optional[Path]]:
    """Construct TalkNetSpect / TalkNetSinger and apply exact 11-block warm-start whenever possible."""
    spect_pre = (
        _find_nemo_file(warm_dir, "TalkNetSinger.nemo", "talknet_singer.nemo")
        if want_singer
        else _find_nemo_file(warm_dir, "talknet_spect.nemo", "TalkNetSpect.nemo")
    )
    any_spect_pre = spect_pre or _find_nemo_file(
        warm_dir, "TalkNetSinger.nemo", "talknet_singer.nemo", "TalkNetSpect.nemo", "talknet_spect.nemo"
    )

    if spect_pre:
        pre_cfg, pre_sd = read_nemo_archive(spect_pre)
        pre_prep = pre_cfg.get("preprocessor") or {}
        pre_sr = int(pre_prep.get("sample_rate", 22050))
        pre_mels = int(pre_cfg.get("n_mels", pre_prep.get("features", 80)))
        pre_is_singer = "singer" in str(pre_cfg.get("target", "")).lower() or "singer" in spect_pre.name.lower()
        if pre_sr == target_talknet_sr and pre_mels == want_mels and pre_is_singer == want_singer:
            spect_model = (TalkNetSinger if want_singer else TalkNetSpect)(pre_cfg)
            spect_model.load_state_dict(pre_sd, strict=False)
            return spect_model, pre_cfg, True, any_spect_pre

    spect_cfg = _default_spect_cfg(is_singer=want_singer, sample_rate=target_talknet_sr)
    fb_sd: Optional[dict[str, torch.Tensor]] = None
    if any_spect_pre:
        pre_cfg, fb_sd = read_nemo_archive(any_spect_pre)
        if pre_cfg.get("model", {}).get("jasper"):
            # Mirror exact pretrained Jasper block schedule so 100% of encoder layers align cleanly
            model_cfg = copy.deepcopy(pre_cfg["model"])
            model_cfg.pop("_target_", None)
            model_cfg["feat_in"] = 130 if want_singer else 128
            spect_cfg["model"] = model_cfg

    spect_model = TalkNetSinger(spect_cfg) if want_singer else TalkNetSpect(spect_cfg)
    if fb_sd is not None:
        _warmstart_spect_model(spect_model, fb_sd, want_singer=want_singer)
    return spect_model, spect_cfg, False, any_spect_pre


def train_voice_pipeline(
    project: DatasetProject,
    voice_name: str,
    output_models_dir: Path,
    model_manager: ModelManager,
    parser: ArpabetTextParser,
    device: torch.device | str,
    cache_dir: Path,
    train_cfg: TalkNetTrainConfig,
    progress_cb: Optional[Callable[[dict], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stop_early_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """
    Unified easy training orchestrator:
    - rvc_only: trains RVC v2 directly on 48kHz master clips (no transcripts required!)
    - talknet_only / singer_only: trains TalkNetDurs + TalkNetPitch + TalkNetSpect/Singer -> .nemo
    - talknet_and_rvc / singer_and_rvc: trains TalkNet AND then trains RVC v2 right after on 48kHz master clips,
      bundling both into models/<slug>/ so the voice immediately appears with RVC enhancement ready!
    """
    dev = torch.device(device)
    clips = [c for c in project.load_clips() if c.enabled]
    _preflight_check(clips, train_cfg, output_models_dir)

    orig_spect_epochs = int(train_cfg.spect_epochs)
    p_def = PRESETS.get(train_cfg.preset, PRESETS["standard"])
    if train_cfg.durs_epochs <= 0:
        train_cfg.durs_epochs = p_def["durs_epochs"]
    if train_cfg.pitch_epochs <= 0:
        train_cfg.pitch_epochs = p_def["pitch_epochs"]
    if train_cfg.spect_epochs <= 0:
        train_cfg.spect_epochs = p_def["spect_epochs"]
    if train_cfg.rvc_epochs <= 0:
        train_cfg.rvc_epochs = p_def["rvc_epochs"]

    patience = int(train_cfg.early_stop_patience) if int(train_cfg.early_stop_patience) > 0 else p_def["patience"]
    rvc_patience = int(train_cfg.early_stop_patience) if int(train_cfg.early_stop_patience) > 0 else p_def["rvc_patience"]

    resolved_bs, resolved_rvc_bs = _resolve_batch_sizes(train_cfg, len(clips), dev)
    train_cfg.batch_size = resolved_bs
    train_cfg.rvc_batch_size = resolved_rvc_bs

    def emit(stage: str, msg: str, **extra):
        if progress_cb:
            progress_cb({"stage": stage, "message": msg, **extra})

    slug = project.slug
    out_voice_dir = output_models_dir / slug
    out_voice_dir.mkdir(parents=True, exist_ok=True)
    result_info: dict[str, Any] = {
        "voice_id": slug,
        "voice_name": voice_name,
        "output_dir": str(out_voice_dir),
        "device": str(dev),
    }

    want_talknet = train_cfg.mode in ("talknet_and_rvc", "singer_and_rvc", "talknet_only", "singer_only")
    want_singer = train_cfg.mode in ("singer_and_rvc", "singer_only")
    want_rvc = train_cfg.mode in ("talknet_and_rvc", "singer_and_rvc", "rvc_only")
    want_voxcpm2 = train_cfg.mode in ("voxcpm2_lora", "voxcpm2_and_seedvc")
    want_seedvc = train_cfg.mode in ("seedvc_v1_f0", "voxcpm2_and_seedvc")

    if want_voxcpm2 or want_seedvc:
        from talknet2.engines import train_seedvc_v1_f0, train_voxcpm2_lora

        def _engine_cb(stage: str, pct: float, msg: str, metrics: Optional[dict[str, Any]] = None) -> None:
            extra: dict[str, Any] = {"progress": float(pct)}
            if metrics:
                extra["metrics"] = metrics
            emit(stage, msg, **extra)

        if want_voxcpm2:
            v_steps = int(train_cfg.voxcpm2_steps) if int(train_cfg.voxcpm2_steps) > 0 else int(p_def.get("voxcpm2_steps", 500))
            vox_res = train_voxcpm2_lora(
                project=project,
                voice_name=voice_name,
                output_models_dir=output_models_dir,
                device=dev,
                cache_dir=cache_dir,
                rank=int(train_cfg.voxcpm2_rank or 64),
                max_steps=v_steps,
                learning_rate=float(train_cfg.voxcpm2_lr or 6e-5),
                auto_emotion_tags=bool(train_cfg.voxcpm2_auto_tags),
                progress_cb=_engine_cb,
                cancel_event=cancel_event,
                stop_early_event=stop_early_event,
            )
            result_info.update(vox_res)

        if want_seedvc:
            s_steps = int(train_cfg.seedvc_steps) if int(train_cfg.seedvc_steps) > 0 else int(p_def.get("seedvc_steps", 1200))
            existing_ckpt = out_voice_dir / "seedvc_v1_f0" / "ft_model.pth"
            svc_res = train_seedvc_v1_f0(
                project=project,
                voice_name=voice_name,
                output_models_dir=output_models_dir,
                device=dev,
                cache_dir=cache_dir,
                max_steps=s_steps,
                resume_ckpt=existing_ckpt if (train_cfg.resume and existing_ckpt.exists()) else None,
                progress_cb=_engine_cb,
                cancel_event=cancel_event,
                stop_early_event=stop_early_event,
            )
            result_info.update(svc_res)

        emit("complete", f"Training complete! Voice '{voice_name}' is ready to use.", progress=1.0)
        return result_info
    is_48k = int(train_cfg.talknet_sample_rate) >= 44100
    target_talknet_sr = 48000 if is_48k else 22050
    result_info["sample_rate"] = target_talknet_sr
    use_bf16 = False  # FP32 keeps small-batch TalkNet BatchNorm and GaussianEmbedding exact

    def _extract_talknet_samples(target_sr: int) -> tuple[list[dict[str, Any]], float, float]:
        sr_48k = int(target_sr) >= 44100
        valid_clips = [c for c in clips if c.text.strip()]
        if not valid_clips:
            raise RuntimeError("TalkNet training requires transcripts. Run Auto-Transcribe in Step 2 first.")

        emit(
            "talknet_prep",
            f"Extracting alignments & RMVPE pitch on {dev} ({target_sr} Hz) for {len(valid_clips)} clips...",
        )
        aligner = load_aligner(dev, cache_dir, extra_dirs=model_manager.config.all_model_dirs())
        pe = PitchExtractor(dev, cache_dir, extra_dirs=model_manager.config.all_model_dirs())

        samples_out: list[dict[str, Any]] = []
        skipped_halluc: list[str] = []

        for idx, c in enumerate(valid_clips):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Training cancelled by user")
            if _is_hallucination_text(c.text, c.duration_sec):
                skipped_halluc.append(c.id)
                continue
            wav_22_p = project.wavs_22k / c.filename
            wav_48_p = project.wavs_48k / c.filename
            if not wav_22_p.exists() and not wav_48_p.exists():
                continue

            if wav_22_p.exists():
                wav_22k, _ = load_audio(wav_22_p, target_sr=22050, mono=True)
            else:
                wav_22k, _ = load_audio(wav_48_p, target_sr=22050, mono=True)

            toks, _ = parser.encode(c.text)
            if not toks:
                continue
            try:
                durs_22k, _ = aligner.align(wav_22k, toks)
            except Exception:
                continue

            if sr_48k:
                if wav_48_p.exists():
                    wav_train, _ = load_audio(wav_48_p, target_sr=48000, mono=True)
                else:
                    wav_train = resample_audio(wav_22k, 22050, 48000)
                target_frames = max(1, len(wav_train) // 480)
                durs = rescale_durations(durs_22k, target_frames)
                f0_res = pe.extract_talknet_f0(
                    wav_train, method="rmvpe", hop_length=480, sr=48000, target_frames=target_frames
                )
            else:
                wav_train = wav_22k
                durs = durs_22k
                f0_res = pe.extract_talknet_f0(wav_22k, method="rmvpe")

            f0 = f0_res.f0_voiced
            vf0 = f0[f0 >= 1e-5]
            samples_out.append(
                {
                    "audio": wav_train,
                    "tokens": toks,
                    "durs": durs,
                    "f0": f0,
                    "vf0": vf0,
                    "clip_id": c.id,
                    "med_f0": float(np.median(vf0)) if vf0.size >= 10 else 0.0,
                }
            )
            if (idx + 1) % max(1, len(valid_clips) // 10) == 0:
                emit("talknet_prep", f"Extracted features {idx + 1}/{len(valid_clips)}", progress=(idx + 1) / len(valid_clips))

        del aligner, pe
        empty_cache(dev)

        if skipped_halluc:
            emit(
                "talknet_prep",
                f"Skipped {len(skipped_halluc)} Whisper hallucination/loop clip(s): {', '.join(skipped_halluc[:6])}",
            )

        if not samples_out:
            raise RuntimeError("No clips aligned cleanly for TalkNet training.")

        if len(samples_out) >= 8:
            valid_meds = [s["med_f0"] for s in samples_out if s["med_f0"] > 0]
            if len(valid_meds) >= 6:
                spk_med = float(np.median(valid_meds))
                filtered = [
                    s
                    for s in samples_out
                    if s["med_f0"] <= 0 or (spk_med * 0.48 <= s["med_f0"] <= spk_med * 2.4)
                ]
                outlier_ids = [
                    s["clip_id"]
                    for s in samples_out
                    if s["med_f0"] > 0 and not (spk_med * 0.48 <= s["med_f0"] <= spk_med * 2.4)
                ]
                if outlier_ids and len(filtered) >= 4:
                    samples_out = filtered
                    emit(
                        "talknet_prep",
                        f"Skipped {len(outlier_ids)} pitch-outlier clip(s) far from speaker median {spk_med:.0f} Hz: {', '.join(outlier_ids[:6])}",
                    )

        voiced_f0_vals = [s.pop("vf0") for s in samples_out if s["vf0"].size > 0]
        for s in samples_out:
            s.pop("clip_id", None)
            s.pop("med_f0", None)

        all_vf0 = np.concatenate(voiced_f0_vals) if voiced_f0_vals else np.array([200.0], dtype=np.float32)
        mean_f0 = float(np.mean(all_vf0))
        std_f0 = max(float(np.std(all_vf0)), 10.0)
        return samples_out, mean_f0, std_f0

    # ------------------------------------------------------------------
    # PART 1: TalkNet / TalkNetSinger training (Native 48 kHz BigVGAN or 22.05 kHz Legacy)
    # ------------------------------------------------------------------
    if want_talknet:
        samples, f0_mean, f0_std = _extract_talknet_samples(target_talknet_sr)
        (out_voice_dir / "f0_info.json").write_text(
            json.dumps({"FO_MEAN": f0_mean, "F0_STD": f0_std}, indent=2), encoding="utf-8"
        )

        train_s, val_s = _split_train_val(samples)
        if orig_spect_epochs <= 0 and train_cfg.preset in ("standard", "best") and len(train_s) < 80:
            steps_per_ep = max(1, (len(train_s) + train_cfg.batch_size - 1) // train_cfg.batch_size)
            target_steps = 2500 if train_cfg.preset == "standard" else 3600
            cap_ep = 350 if train_cfg.preset == "standard" else 500
            scaled_ep = (target_steps + steps_per_ep - 1) // steps_per_ep
            train_cfg.spect_epochs = min(cap_ep, max(train_cfg.spect_epochs, scaled_ep))

        warm_dir = _find_warmstart_dir(model_manager, cache_dir, train_cfg.warmstart_voice_id)
        if warm_dir:
            emit(
                "talknet_init",
                f"Warm-starting TalkNet weights from {warm_dir.name} ({len(train_s)} train / {len(val_s)} val clips)",
            )

        collate_raw = _make_collate(parser.vocab.pad)
        train_ds_raw = _TalkNetDataset(train_s, blank_id=parser.vocab.blank, pad_id=parser.vocab.pad)
        dl = DataLoader(
            train_ds_raw,
            batch_size=min(train_cfg.batch_size, len(train_ds_raw)),
            shuffle=True,
            collate_fn=collate_raw,
        )
        val_dl_raw: Optional[DataLoader] = None
        if val_s:
            val_ds_raw = _TalkNetDataset(val_s, blank_id=parser.vocab.blank, pad_id=parser.vocab.pad)
            val_dl_raw = DataLoader(
                val_ds_raw,
                batch_size=min(max(train_cfg.batch_size, 8), len(val_ds_raw)),
                shuffle=False,
                collate_fn=collate_raw,
            )

        # 1a) Train TalkNetDurs
        durs_pre = _find_nemo_file(warm_dir, "talknet_durs.nemo", "TalkNetDurs.nemo")
        if durs_pre:
            durs_cfg, durs_sd = read_nemo_archive(durs_pre)
            durs_cfg["sample_rate"] = target_talknet_sr
            durs_cfg["hop_length"] = 480 if is_48k else 256
            durs_model = TalkNetDurs(durs_cfg)
            durs_model.load_state_dict(durs_sd, strict=False)
        else:
            durs_cfg = _default_durs_cfg()
            durs_cfg["sample_rate"] = target_talknet_sr
            durs_cfg["hop_length"] = 480 if is_48k else 256
            durs_model = TalkNetDurs(durs_cfg)

        def durs_step(m: TalkNetDurs, batch):
            _, _, text, text_len, durs, _, _ = batch
            text, text_len, durs = text.to(dev), text_len.to(dev), durs.to(dev)
            with autocast_ctx(dev, enabled=use_bf16, dtype=torch.bfloat16):
                pred = m(text, text_len)
            return m.compute_loss(durs, text_len, pred.float())

        stopped = _run_train_loop(
            durs_model, dl, train_cfg.durs_epochs, train_cfg.learning_rate, train_cfg.min_learning_rate,
            dev, durs_step, "TalkNetDurs", progress_cb, cancel_event,
            val_dl=val_dl_raw,
            auto_stop=train_cfg.auto_stop,
            patience=max(15, patience // 2),
            min_epochs=min(15, train_cfg.durs_epochs // 3),
            eval_every=2,
            stop_early_event=stop_early_event,
        )
        if stopped and stop_early_event:
            stop_early_event.clear()
        save_talknet_nemo(durs_model, durs_cfg, out_voice_dir / "TalkNetDurs.nemo")
        del durs_model
        empty_cache(dev)

        # 1b) Train TalkNetPitch
        pitch_pre = _find_nemo_file(warm_dir, "talknet_pitch.nemo", "TalkNetPitch.nemo")
        if pitch_pre:
            pitch_cfg, pitch_sd = read_nemo_archive(pitch_pre)
            pitch_cfg["f0_mean"] = f0_mean
            pitch_cfg["f0_std"] = f0_std
            pitch_cfg["sample_rate"] = target_talknet_sr
            pitch_cfg["hop_length"] = 480 if is_48k else 256
            pitch_model = TalkNetPitch(pitch_cfg)
            pitch_model.load_state_dict(pitch_sd, strict=False)
        else:
            pitch_cfg = _default_pitch_cfg(f0_mean, f0_std)
            pitch_cfg["sample_rate"] = target_talknet_sr
            pitch_cfg["hop_length"] = 480 if is_48k else 256
            pitch_model = TalkNetPitch(pitch_cfg)

        def pitch_step(m: TalkNetPitch, batch):
            _, _, text, text_len, durs, f0, f0_mask = batch
            text, text_len, durs, f0, f0_mask = (
                text.to(dev), text_len.to(dev), durs.to(dev), f0.to(dev), f0_mask.to(dev)
            )
            with autocast_ctx(dev, enabled=use_bf16, dtype=torch.bfloat16):
                p_sil, p_body = m(text, text_len, durs)
            return m.compute_loss(f0, f0_mask, p_sil.float(), p_body.float())

        stopped = _run_train_loop(
            pitch_model, dl, train_cfg.pitch_epochs, train_cfg.learning_rate, train_cfg.min_learning_rate,
            dev, pitch_step, "TalkNetPitch", progress_cb, cancel_event,
            val_dl=val_dl_raw,
            auto_stop=train_cfg.auto_stop,
            patience=max(20, patience // 2),
            min_epochs=min(20, train_cfg.pitch_epochs // 3),
            eval_every=3,
            stop_early_event=stop_early_event,
        )
        if stopped and stop_early_event:
            stop_early_event.clear()
        save_talknet_nemo(pitch_model, pitch_cfg, out_voice_dir / "TalkNetPitch.nemo")
        del pitch_model
        empty_cache(dev)

        # 1c) Train TalkNetSpect or TalkNetSinger (256-mel 48 kHz BigVGAN OR 80-mel 22.05 kHz HiFi-GAN)
        want_mels = 256 if is_48k else 80
        spect_model, spect_cfg, loaded_exact, any_spect_pre = _prepare_spect_model(
            warm_dir=warm_dir,
            target_talknet_sr=target_talknet_sr,
            want_mels=want_mels,
            want_singer=want_singer,
        )

        # Precompute target mel spectrograms once on GPU/XPU for clean, fast multi-hundred-epoch training
        spect_model.to(dev).eval()
        with torch.no_grad():
            mel_sum = torch.zeros(want_mels, dtype=torch.float64, device=dev)
            mel_frames_total = 0
            train_ids = set(id(s) for s in train_s)
            for s in samples:
                wt = torch.from_numpy(s["audio"]).unsqueeze(0).to(dev)
                wl = torch.tensor([len(s["audio"])], dtype=torch.long, device=dev)
                tm, ml = spect_model.preprocessor(wt, wl)
                ml_int = max(1, int(ml[0].item()))
                s["mel"] = tm[0, :, :ml_int].detach().cpu()
                s["mel_len"] = ml_int
                if id(s) in train_ids:
                    mel_sum += tm[0, :, :ml_int].double().sum(dim=-1)
                    mel_frames_total += ml_int
            if not loaded_exact and mel_frames_total > 0:
                spect_model.proj.bias.data.copy_((mel_sum / float(mel_frames_total)).float())

        pad_val = float((spect_cfg.get("preprocessor") or {}).get("pad_value", -11.512925))
        collate_mel = _make_collate(parser.vocab.pad, mel_pad_value=pad_val, precomputed_mel=True)
        train_ds_mel = _TalkNetDataset(train_s, blank_id=parser.vocab.blank, pad_id=parser.vocab.pad, use_precomputed_mel=True)
        dl_mel = DataLoader(
            train_ds_mel,
            batch_size=min(train_cfg.batch_size, len(train_ds_mel)),
            shuffle=True,
            collate_fn=collate_mel,
        )
        val_dl_mel: Optional[DataLoader] = None
        if val_s:
            val_ds_mel = _TalkNetDataset(val_s, blank_id=parser.vocab.blank, pad_id=parser.vocab.pad, use_precomputed_mel=True)
            val_dl_mel = DataLoader(
                val_ds_mel,
                batch_size=min(max(train_cfg.batch_size, 8), len(val_ds_mel)),
                shuffle=False,
                collate_fn=collate_mel,
            )

        l1_w = 0.5 if is_48k else 0.35

        def spect_step(m: TalkNetSpect, batch):
            true_mel, mel_len, text, text_len, durs, f0, _ = batch
            true_mel, mel_len = true_mel.to(dev), mel_len.to(dev)
            text, text_len, durs, f0 = text.to(dev), text_len.to(dev), durs.to(dev), f0.to(dev)
            with autocast_ctx(dev, enabled=use_bf16, dtype=torch.bfloat16):
                pred_mel = m(text, text_len, durs, f0)
            return m.compute_loss(true_mel, mel_len, pred_mel.float(), l1_weight=l1_w)

        stage_lbl = f"{'TalkNetSinger' if want_singer else 'TalkNetSpect'} ({'48k' if is_48k else '22k'})"
        finetune_epochs = int(train_cfg.spect_epochs)

        # Stage 1 (Cross-rate / new 256-mel head): Warm up only proj.* while keeping pretrained encoder + BN stats frozen
        if not loaded_exact and any_spect_pre is not None and train_cfg.spect_epochs >= 20:
            warmup_epochs = min(25, max(10, train_cfg.spect_epochs // 8))
            finetune_epochs = max(1, train_cfg.spect_epochs - warmup_epochs)
            for name, param in spect_model.named_parameters():
                param.requires_grad = name.startswith("proj.")
            stopped = _run_train_loop(
                spect_model, dl_mel, warmup_epochs, 4e-3, 1e-3,
                dev, spect_step, f"{stage_lbl} Warmup", progress_cb, cancel_event,
                val_dl=val_dl_mel,
                auto_stop=False,
                eval_every=max(1, warmup_epochs // 3),
                freeze_bn=True,
                stop_early_event=stop_early_event,
            )
            if stopped and stop_early_event:
                stop_early_event.clear()

        # Stage 2: Fine-tune (optionally freezing lower Jasper blocks + phoneme embeddings to protect consonants)
        for param in spect_model.parameters():
            param.requires_grad = True

        n_enc = len(spect_model.model.encoder)
        n_freeze = (
            max(0, min(int(train_cfg.freeze_lower_blocks), n_enc - 1))
            if (any_spect_pre is not None and int(train_cfg.freeze_lower_blocks) > 0)
            else 0
        )
        frozen_mods: list[nn.Module] = []
        if n_freeze > 0:
            for p in spect_model.embed.parameters():
                p.requires_grad = False
            frozen_mods.append(spect_model.embed)
            for bi in range(n_freeze):
                blk = spect_model.model.encoder[bi]
                for p in blk.parameters():
                    p.requires_grad = False
                frozen_mods.append(blk)
            emit(
                "talknet_freeze",
                f"Freezing lower {n_freeze}/{n_enc} Jasper blocks + phoneme embeddings to keep pretrained consonant clarity.",
            )

        enc_params = [p for n, p in spect_model.named_parameters() if p.requires_grad and not n.startswith("proj.")]
        head_params = [p for n, p in spect_model.named_parameters() if p.requires_grad and n.startswith("proj.")]
        spect_lr = float(train_cfg.learning_rate)
        if not loaded_exact:
            param_groups = [
                {"params": enc_params, "lr": min(3e-4, spect_lr)},
                {"params": head_params, "lr": 1e-3},
            ]
        elif n_freeze > 0:
            param_groups = [
                {"params": enc_params, "lr": min(3e-4, spect_lr)},
                {"params": head_params, "lr": min(6e-4, spect_lr * 1.25)},
            ]
        else:
            param_groups = None

        stopped = _run_train_loop(
            spect_model, dl_mel, finetune_epochs, spect_lr, train_cfg.min_learning_rate,
            dev, spect_step, stage_lbl, progress_cb, cancel_event,
            val_dl=val_dl_mel,
            param_groups=param_groups,
            auto_stop=train_cfg.auto_stop,
            patience=patience,
            min_epochs=min(30, max(1, finetune_epochs // 4)),
            eval_every=5,
            frozen_modules=frozen_mods or None,
            stop_early_event=stop_early_event,
            weight_decay=1e-3 if n_freeze > 0 else 1e-6,
        )
        if stopped and stop_early_event:
            stop_early_event.clear()

        out_name = "TalkNetSinger.nemo" if want_singer else "TalkNetSpect.nemo"
        save_talknet_nemo(spect_model, spect_cfg, out_voice_dir / out_name)
        for s in samples:
            s.pop("mel", None)
        del spect_model
        empty_cache(dev)

        # Legacy 22.05 kHz voices need a companion hifiganmodel; 48 kHz voices use shared universal BigVGAN-48k
        if not is_48k:
            hifi_src = (warm_dir / "hifiganmodel") if (warm_dir and (warm_dir / "hifiganmodel").exists()) else None
            if hifi_src is None:
                try:
                    hifi_src = model_manager.ensure_shared_asset("hifigan_universal_g")
                except Exception:
                    hifi_src = None
            if hifi_src is not None and not (out_voice_dir / "hifiganmodel").exists():
                shutil.copy2(hifi_src, out_voice_dir / "hifiganmodel")

    def _write_talknet_meta(rvc_p: Optional[Path] = None, rvc_i: Optional[Path] = None) -> None:
        meta_path = out_voice_dir / "talknet2_meta.json"
        if rvc_p is None:
            if meta_path.exists():
                try:
                    prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    prev_p = prev_meta.get("rvc_model")
                    if prev_p and Path(prev_p).exists():
                        rvc_p = Path(prev_p)
                        prev_i = prev_meta.get("rvc_index")
                        if prev_i and Path(prev_i).exists():
                            rvc_i = Path(prev_i)
                except Exception:
                    pass
            if rvc_p is None:
                pths = sorted(out_voice_dir.glob("*.pth"))
                if pths:
                    rvc_p = pths[0]
                    idxs = sorted(out_voice_dir.glob("*.index"))
                    if idxs:
                        rvc_i = idxs[0]

        meta = {
            "name": voice_name.strip() or slug,
            "source": "trained",
            "is_singing": want_singer,
            "sample_rate": target_talknet_sr,
            "vocoder_type": "bigvgan_48k" if is_48k else "hifigan",
            "rvc_model": str(rvc_p) if rvc_p else None,
            "rvc_index": str(rvc_i) if rvc_i else None,
            "notes": f"Trained with ControllableTalkNet 2.0 ({train_cfg.mode}, {train_cfg.preset}, {target_talknet_sr // 1000} kHz)",
        }
        tmp_meta = meta_path.with_suffix(".json.tmp")
        with open(tmp_meta, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta, indent=2))
            f.flush()
            os.fsync(f.fileno())
        tmp_meta.replace(meta_path)

    if want_talknet:
        # Persist TalkNet metadata immediately after Part 1 so the voice remains usable even if Part 2 is interrupted
        _write_talknet_meta()

    # ------------------------------------------------------------------
    # PART 2: RVC v2 training on 48 kHz master clips (after TalkNet or standalone!)
    # ------------------------------------------------------------------
    existing_talknet = (out_voice_dir / "TalkNetSpect.nemo").exists() or (out_voice_dir / "TalkNetSinger.nemo").exists()
    rvc_pth: Optional[Path] = None
    rvc_idx: Optional[Path] = None
    if want_rvc:
        from talknet2.rvc.trainer import RVCTrainConfig, train_rvc_v2

        wavs_48k = [project.wavs_48k / c.filename for c in clips if (project.wavs_48k / c.filename).exists()]
        rvc_out_dir = out_voice_dir if (want_talknet or existing_talknet) else Path(model_manager.config.rvc_models_dir)
        rvc_out_dir.mkdir(parents=True, exist_ok=True)
        rvc_pth, rvc_idx = train_rvc_v2(
            audio_paths=wavs_48k,
            output_dir=rvc_out_dir,
            voice_name=slug,
            device=dev,
            cache_dir=cache_dir,
            train_cfg=RVCTrainConfig(
                sample_rate=train_cfg.rvc_sample_rate,
                epochs=train_cfg.rvc_epochs,
                batch_size=train_cfg.rvc_batch_size,
                auto_stop=train_cfg.auto_stop,
                patience=rvc_patience,
                min_epochs=min(80, max(10, train_cfg.rvc_epochs // 3)),
                pretrain=train_cfg.rvc_pretrain,
                resume=bool(train_cfg.resume),
            ),
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            stop_early_event=stop_early_event,
            resume_path=project.root / "rvc_resume.pt",
        )
        result_info["rvc_model"] = str(rvc_pth)
        result_info["rvc_index"] = str(rvc_idx) if rvc_idx else None

    if want_talknet:
        _write_talknet_meta(rvc_pth, rvc_idx)
    elif existing_talknet and rvc_pth is not None:
        meta_path = out_voice_dir / "talknet2_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        else:
            meta = {}
        meta.setdefault("name", voice_name.strip() or slug)
        meta.setdefault("source", "trained")
        meta.setdefault("is_singing", (out_voice_dir / "TalkNetSinger.nemo").exists())
        meta.setdefault("sample_rate", target_talknet_sr)
        meta.setdefault("vocoder_type", "bigvgan_48k" if int(meta.get("sample_rate", target_talknet_sr)) >= 44100 else "hifigan")
        meta["rvc_model"] = str(rvc_pth)
        meta["rvc_index"] = str(rvc_idx) if rvc_idx else None
        tmp_meta = meta_path.with_suffix(".json.tmp")
        with open(tmp_meta, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta, indent=2))
            f.flush()
            os.fsync(f.fileno())
        tmp_meta.replace(meta_path)

    emit("complete", f"Training complete! Voice '{voice_name}' is ready to use.", progress=1.0)
    return result_info


def auto_prepare_and_train(
    project: DatasetProject,
    voice_name: str,
    output_models_dir: Path,
    model_manager: ModelManager,
    parser: ArpabetTextParser,
    device: torch.device | str,
    cache_dir: Path,
    train_cfg: TalkNetTrainConfig,
    language: str = "en",
    whisper_model: Optional[str] = None,
    whisper_getter: Optional[Callable[[], Any]] = None,
    progress_cb: Optional[Callable[[dict], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stop_early_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """
    Foolproof 1-Click Auto-Prepare & Train orchestrator:
    1. Auto-slices uploaded raw recordings into 48 kHz + 22.05 kHz clips if not sliced yet.
    2. For TalkNet/Singer modes, runs Whisper auto-transcription + alignment check + auto-clean if transcripts are missing.
    3. Trains native 48 kHz TalkNet/TalkNetSinger and/or 48 kHz RVC v2 automatically with hardware-safe settings.
    """
    dev = torch.device(device)
    clips = project.load_clips()
    if not clips:
        if not project.list_raw_files():
            raise RuntimeError("No audio uploaded yet. Upload raw voice files in Step 1 first.")
        project.slice_all_raw(progress_cb=progress_cb)
        clips = project.load_clips()

    want_transcripts = train_cfg.mode in (
        "talknet_and_rvc",
        "singer_and_rvc",
        "talknet_only",
        "singer_only",
        "voxcpm2_lora",
        "voxcpm2_and_seedvc",
    )
    if want_transcripts:
        enabled = [c for c in clips if c.enabled]
        transcribed = [c for c in enabled if c.text.strip()]
        if not enabled or len(transcribed) < max(1, (len(enabled) + 1) // 2):
            temp_whisper = None
            if whisper_getter is not None:
                cand = whisper_getter()
                if getattr(cand, "device", dev) == dev:
                    whisper = cand
                else:
                    from talknet2.whisper_asr import WhisperTranscriber

                    temp_whisper = WhisperTranscriber(
                        device=dev, model_id=whisper_model or "openai/whisper-large-v3-turbo"
                    )
                    whisper = temp_whisper
            else:
                from talknet2.whisper_asr import WhisperTranscriber

                temp_whisper = WhisperTranscriber(
                    device=dev, model_id=whisper_model or "openai/whisper-large-v3-turbo"
                )
                whisper = temp_whisper
            aligner = load_aligner(dev, cache_dir, extra_dirs=model_manager.config.all_model_dirs())
            try:
                project.transcribe_and_score(
                    whisper=whisper,
                    parser=parser,
                    aligner=aligner,
                    language=language,
                    whisper_model=whisper_model,
                    progress_cb=progress_cb,
                )
            finally:
                del aligner
                if temp_whisper is not None:
                    del temp_whisper
                empty_cache(dev)
            project.auto_clean_clips()

    return train_voice_pipeline(
        project=project,
        voice_name=voice_name,
        output_models_dir=output_models_dir,
        model_manager=model_manager,
        parser=parser,
        device=dev,
        cache_dir=cache_dir,
        train_cfg=train_cfg,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        stop_early_event=stop_early_event,
    )


def get_project_resume_info(project: DatasetProject, models_dir: Path) -> dict[str, Any]:
    """Inspect existing TalkNet / RVC artifacts so the UI can enable 1-click Resume Training cleanly."""
    vdir = Path(models_dir) / project.slug
    has_talknet = vdir.exists() and (
        (vdir / "TalkNetSpect.nemo").exists() or (vdir / "TalkNetSinger.nemo").exists()
    )
    resume_pt = project.root / "rvc_resume.pt"
    has_rvc_resume = resume_pt.exists()
    rvc_resume_epoch: Optional[int] = None
    rvc_pretrain: Optional[str] = None
    meta_p = project.root / "rvc_resume_meta.json"
    if has_rvc_resume and meta_p.exists():
        try:
            rm = json.loads(meta_p.read_text(encoding="utf-8"))
            rvc_resume_epoch = int(rm.get("epoch")) if rm.get("epoch") is not None else None
            rvc_pretrain = str(rm.get("pretrain")) if rm.get("pretrain") else None
        except Exception:
            pass
    has_rvc_model = (vdir / f"{project.slug}_rvc.pth").exists()
    if not has_rvc_model:
        has_rvc_model = any(vdir.glob("*.pth")) if vdir.exists() else False

    can_resume = bool(has_talknet or has_rvc_resume)
    parts: list[str] = []
    if has_talknet:
        parts.append("TalkNet saved")
    if has_rvc_resume:
        parts.append(f"RVC ckpt @ ep {rvc_resume_epoch}" if rvc_resume_epoch else "RVC resume ckpt")
    elif has_rvc_model:
        parts.append("RVC .pth saved")
    elif has_talknet:
        parts.append("RVC incomplete/missing")
    summary = ", ".join(parts) if parts else "No prior checkpoint yet"
    return {
        "can_resume": can_resume,
        "has_talknet": has_talknet,
        "has_rvc_resume": has_rvc_resume,
        "rvc_resume_epoch": rvc_resume_epoch,
        "rvc_pretrain": rvc_pretrain,
        "has_rvc_model": has_rvc_model,
        "summary": summary,
    }


def resume_voice_training(
    project: DatasetProject,
    voice_name: str,
    output_models_dir: Path,
    model_manager: ModelManager,
    parser: ArpabetTextParser,
    device: torch.device | str,
    cache_dir: Path,
    train_cfg: TalkNetTrainConfig,
    language: str = "en",
    whisper_model: Optional[str] = None,
    whisper_getter: Optional[Callable[[], Any]] = None,
    progress_cb: Optional[Callable[[dict], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stop_early_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Resume interrupted TalkNet/RVC training or continue fine-tuning an existing voice cleanly."""
    info = get_project_resume_info(project, output_models_dir)
    if not info["can_resume"]:
        raise RuntimeError(
            f"No saved TalkNet or RVC checkpoint found to resume for '{project.slug}'. Start training first."
        )

    cfg = copy.copy(train_cfg)
    cfg.resume = True
    if info["has_talknet"]:
        cfg.warmstart_voice_id = project.slug
    # If TalkNet already finished and RVC was cut short or has a resume ckpt while combined mode is selected,
    # resume directly on RVC without wiping or redoing the completed TalkNet stage!
    if info["has_talknet"] and cfg.mode in ("talknet_and_rvc", "singer_and_rvc"):
        if info["has_rvc_resume"] or not info["has_rvc_model"]:
            cfg.mode = "rvc_only"
            if progress_cb:
                progress_cb(
                    {
                        "stage": "resume",
                        "message": f"Resuming {project.slug} ({info['summary']}): continuing RVC v2 directly (keeping finished TalkNet).",
                    }
                )
        elif progress_cb:
            progress_cb(
                {
                    "stage": "resume",
                    "message": f"Continuing both TalkNet (from saved {project.slug}) and RVC v2 to convergence.",
                }
            )
    elif info["has_talknet"] and progress_cb:
        progress_cb(
            {
                "stage": "resume",
                "message": f"Continuing TalkNet fine-tuning from saved {project.slug} checkpoint.",
            }
        )

    return auto_prepare_and_train(
        project=project,
        voice_name=voice_name,
        output_models_dir=output_models_dir,
        model_manager=model_manager,
        parser=parser,
        device=device,
        cache_dir=cache_dir,
        train_cfg=cfg,
        language=language,
        whisper_model=whisper_model,
        whisper_getter=whisper_getter,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        stop_early_event=stop_early_event,
    )

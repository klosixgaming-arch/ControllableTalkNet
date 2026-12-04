"""Plain-PyTorch TalkNet / TalkNetSinger trainer (CUDA/XPU/ROCm/CPU) exporting 100% legacy-compatible .nemo."""

from __future__ import annotations

import copy
import json
import random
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
from talknet2.device import empty_cache, get_system_info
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
from talknet2.training.dataset_prep import DatasetClip, DatasetProject


@dataclass
class TalkNetTrainConfig:
    mode: str = "talknet_and_rvc"  # talknet_and_rvc | singer_and_rvc | rvc_only | talknet_only | singer_only
    preset: str = "standard"  # quick | standard | best
    talknet_sample_rate: int = 48000  # 48000 (Native BigVGAN-48k) | 22050 (Legacy HiFi-GAN)
    durs_epochs: int = 15
    pitch_epochs: int = 35
    spect_epochs: int = 120
    batch_size: int = 0  # 0 = auto-safe for Intel Arc XPU / NVIDIA / AMD / CPU
    learning_rate: float = 5e-4
    min_learning_rate: float = 3e-6
    warmstart_voice_id: Optional[str] = None  # optional existing local voice to fine-tune from!
    rvc_sample_rate: int = 48000
    rvc_epochs: int = 100
    rvc_batch_size: int = 0  # 0 = auto-safe


PRESETS: dict[str, dict[str, int]] = {
    "quick": {"durs_epochs": 10, "pitch_epochs": 20, "spect_epochs": 50, "rvc_epochs": 50},
    "standard": {"durs_epochs": 20, "pitch_epochs": 45, "spect_epochs": 150, "rvc_epochs": 120},
    "best": {"durs_epochs": 30, "pitch_epochs": 60, "spect_epochs": 250, "rvc_epochs": 220},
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
    def __init__(self, samples: list[dict[str, Any]], blank_id: int, pad_id: int):
        self.samples = samples
        self.blank_id = blank_id
        self.pad_id = pad_id

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        audio = torch.from_numpy(s["audio"]).float()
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
        return audio, len(audio), blanked, len(blanked), durs, f0


def _make_collate(pad_id: int):
    def collate(batch):
        audios, audio_lens, texts, text_lens, durs, f0s = zip(*batch)
        audio_t = merge_tensors(list(audios), value=0.0, dtype=torch.float32)
        audio_len_t = torch.tensor(audio_lens, dtype=torch.long)
        text_t = merge_tensors(list(texts), value=pad_id, dtype=torch.long)
        text_len_t = torch.tensor(text_lens, dtype=torch.long)
        durs_t = merge_tensors(list(durs), value=0, dtype=torch.long)
        f0_t = merge_tensors(list(f0s), value=0.0, dtype=torch.float32)
        max_f0 = f0_t.shape[-1]
        f0_lens = torch.tensor([len(x) for x in f0s], dtype=torch.long)
        f0_mask = torch.arange(max_f0).unsqueeze(0) < f0_lens.unsqueeze(1)
        return audio_t, audio_len_t, text_t, text_len_t, durs_t, f0_t, f0_mask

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
) -> None:
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=min_lr)
    cur_bs = int(dl.batch_size or 8)
    best_loss = float("inf")
    best_sd: Optional[dict[str, torch.Tensor]] = None

    for epoch in range(1, epochs + 1):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user")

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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
        sched.step()
        avg_loss = total_loss / max(n_b, 1)
        if epochs >= 5 and n_b > 0 and avg_loss < best_loss:
            best_loss = avg_loss
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if progress_cb:
            progress_cb(
                {
                    "stage": stage_name,
                    "message": f"{stage_name} Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | lr={sched.get_last_lr()[0]:.2e}",
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "progress": epoch / max(epochs, 1),
                    "loss": round(avg_loss, 5),
                }
            )
    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()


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
        elif is_shared or mem_gb < 16.0:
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

    want_talknet = train_cfg.mode in ("talknet_and_rvc", "singer_and_rvc", "talknet_only", "singer_only")
    if want_talknet:
        valid_clips = [c for c in clips if c.text.strip()]
        if not valid_clips:
            raise RuntimeError(
                "TalkNet training needs transcripts. Click Auto-Transcribe in Step 2 (or use 1-Click Auto-Train), "
                "or switch mode to 'RVC v2 Only' if you don't have transcripts."
            )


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

    # Apply preset overrides if preset specified
    if train_cfg.preset in PRESETS:
        p = PRESETS[train_cfg.preset]
        if train_cfg.durs_epochs <= 0:
            train_cfg.durs_epochs = p["durs_epochs"]
        if train_cfg.pitch_epochs <= 0:
            train_cfg.pitch_epochs = p["pitch_epochs"]
        if train_cfg.spect_epochs <= 0:
            train_cfg.spect_epochs = p["spect_epochs"]
        if train_cfg.rvc_epochs <= 0:
            train_cfg.rvc_epochs = p["rvc_epochs"]

    resolved_bs, resolved_rvc_bs = _resolve_batch_sizes(train_cfg, len(clips), dev)
    train_cfg.batch_size = resolved_bs
    train_cfg.rvc_batch_size = resolved_rvc_bs

    def emit(stage: str, msg: str, **extra):
        if progress_cb:
            progress_cb({"stage": stage, "message": msg, **extra})

    slug = project.slug
    out_voice_dir = output_models_dir / slug
    out_voice_dir.mkdir(parents=True, exist_ok=True)
    result_info: dict[str, Any] = {"voice_id": slug, "voice_name": voice_name, "output_dir": str(out_voice_dir)}

    want_talknet = train_cfg.mode in ("talknet_and_rvc", "singer_and_rvc", "talknet_only", "singer_only")
    want_singer = train_cfg.mode in ("singer_and_rvc", "singer_only")
    want_rvc = train_cfg.mode in ("talknet_and_rvc", "singer_and_rvc", "rvc_only")
    is_48k = int(train_cfg.talknet_sample_rate) >= 44100
    target_talknet_sr = 48000 if is_48k else 22050
    result_info["sample_rate"] = target_talknet_sr

    # ------------------------------------------------------------------
    # PART 1: TalkNet / TalkNetSinger training (Native 48 kHz BigVGAN or 22.05 kHz Legacy)
    # ------------------------------------------------------------------
    if want_talknet:
        valid_clips = [c for c in clips if c.text.strip()]
        if not valid_clips:
            raise RuntimeError("TalkNet training requires transcripts. Run Auto-Transcribe in Step 2 first.")

        emit(
            "talknet_prep",
            f"Extracting GPU/XPU alignments & RMVPE pitch ({target_talknet_sr} Hz) for {len(valid_clips)} clips...",
        )
        aligner = load_aligner(dev, cache_dir, extra_dirs=model_manager.config.all_model_dirs())
        pe = PitchExtractor(dev, cache_dir, extra_dirs=model_manager.config.all_model_dirs())

        samples: list[dict[str, Any]] = []
        voiced_f0_vals: list[np.ndarray] = []

        for idx, c in enumerate(valid_clips):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Training cancelled by user")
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

            if is_48k:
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
            if vf0.size > 0:
                voiced_f0_vals.append(vf0)
            samples.append({"audio": wav_train, "tokens": toks, "durs": durs, "f0": f0})
            if (idx + 1) % max(1, len(valid_clips) // 10) == 0:
                emit("talknet_prep", f"Extracted features {idx + 1}/{len(valid_clips)}", progress=(idx + 1) / len(valid_clips))

        del aligner, pe
        empty_cache(dev)

        if not samples:
            raise RuntimeError("No clips aligned cleanly for TalkNet training.")

        all_vf0 = np.concatenate(voiced_f0_vals) if voiced_f0_vals else np.array([200.0], dtype=np.float32)
        f0_mean = float(np.mean(all_vf0))
        f0_std = max(float(np.std(all_vf0)), 10.0)
        (out_voice_dir / "f0_info.json").write_text(
            json.dumps({"FO_MEAN": f0_mean, "F0_STD": f0_std}, indent=2), encoding="utf-8"
        )

        warm_dir = _find_warmstart_dir(model_manager, cache_dir, train_cfg.warmstart_voice_id)
        if warm_dir:
            emit("talknet_init", f"Warm-starting TalkNet weights from {warm_dir.name}")

        ds = _TalkNetDataset(samples, blank_id=parser.vocab.blank, pad_id=parser.vocab.pad)
        dl = DataLoader(
            ds,
            batch_size=min(train_cfg.batch_size, len(ds)),
            shuffle=True,
            collate_fn=_make_collate(parser.vocab.pad),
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
            pred = m(text, text_len)
            return m.compute_loss(durs, text_len, pred)

        _run_train_loop(
            durs_model, dl, train_cfg.durs_epochs, train_cfg.learning_rate, train_cfg.min_learning_rate,
            dev, durs_step, "TalkNetDurs", progress_cb, cancel_event,
        )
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
            p_sil, p_body = m(text, text_len, durs)
            return m.compute_loss(f0, f0_mask, p_sil, p_body)

        _run_train_loop(
            pitch_model, dl, train_cfg.pitch_epochs, train_cfg.learning_rate, train_cfg.min_learning_rate,
            dev, pitch_step, "TalkNetPitch", progress_cb, cancel_event,
        )
        save_talknet_nemo(pitch_model, pitch_cfg, out_voice_dir / "TalkNetPitch.nemo")
        del pitch_model
        empty_cache(dev)

        # 1c) Train TalkNetSpect or TalkNetSinger (256-mel 48 kHz BigVGAN OR 80-mel 22.05 kHz HiFi-GAN)
        want_mels = 256 if is_48k else 80
        spect_pre = (
            _find_nemo_file(warm_dir, "TalkNetSinger.nemo", "talknet_singer.nemo")
            if want_singer
            else _find_nemo_file(warm_dir, "talknet_spect.nemo", "TalkNetSpect.nemo")
        )
        any_spect_pre = spect_pre or _find_nemo_file(
            warm_dir, "TalkNetSinger.nemo", "talknet_singer.nemo", "TalkNetSpect.nemo", "talknet_spect.nemo"
        )

        loaded_exact = False
        if spect_pre:
            pre_cfg, pre_sd = read_nemo_archive(spect_pre)
            pre_prep = pre_cfg.get("preprocessor") or {}
            pre_sr = int(pre_prep.get("sample_rate", 22050))
            pre_mels = int(pre_cfg.get("n_mels", pre_prep.get("features", 80)))
            pre_is_singer = "singer" in str(pre_cfg.get("target", "")).lower() or "singer" in spect_pre.name.lower()
            if pre_sr == target_talknet_sr and pre_mels == want_mels and pre_is_singer == want_singer:
                spect_cfg = pre_cfg
                spect_cls = TalkNetSinger if want_singer else TalkNetSpect
                spect_model = spect_cls(spect_cfg)
                spect_model.load_state_dict(pre_sd, strict=False)
                loaded_exact = True

        if not loaded_exact:
            spect_cfg = _default_spect_cfg(is_singer=want_singer, sample_rate=target_talknet_sr)
            spect_model = TalkNetSinger(spect_cfg) if want_singer else TalkNetSpect(spect_cfg)
            # Warm-start encoder & embedding weights cleanly from any existing checkpoint (22k->48k or Spect->Singer!)
            if any_spect_pre:
                _, fb_sd = read_nemo_archive(any_spect_pre)
                own = spect_model.state_dict()
                compat = {
                    k: v
                    for k, v in fb_sd.items()
                    if k in own and not k.startswith("preprocessor.") and own[k].shape == v.shape
                }
                spect_model.load_state_dict(compat, strict=False)

        l1_w = 0.5 if is_48k else 0.0

        def spect_step(m: TalkNetSpect, batch):
            audio, audio_len, text, text_len, durs, f0, _ = batch
            audio, audio_len = audio.to(dev), audio_len.to(dev)
            text, text_len, durs, f0 = text.to(dev), text_len.to(dev), durs.to(dev), f0.to(dev)
            with torch.no_grad():
                true_mel, mel_len = m.preprocessor(audio, audio_len)
            pred_mel = m(text, text_len, durs, f0)
            return m.compute_loss(true_mel, mel_len, pred_mel, l1_weight=l1_w)

        stage_lbl = f"{'TalkNetSinger' if want_singer else 'TalkNetSpect'} ({'48k' if is_48k else '22k'})"
        _run_train_loop(
            spect_model, dl, train_cfg.spect_epochs, train_cfg.learning_rate, train_cfg.min_learning_rate,
            dev, spect_step, stage_lbl, progress_cb, cancel_event,
        )
        out_name = "TalkNetSinger.nemo" if want_singer else "TalkNetSpect.nemo"
        save_talknet_nemo(spect_model, spect_cfg, out_voice_dir / out_name)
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

    # ------------------------------------------------------------------
    # PART 2: RVC v2 training on 48 kHz master clips (after TalkNet or standalone!)
    # ------------------------------------------------------------------
    rvc_pth: Optional[Path] = None
    rvc_idx: Optional[Path] = None
    if want_rvc:
        from talknet2.rvc.trainer import RVCTrainConfig, train_rvc_v2

        wavs_48k = [project.wavs_48k / c.filename for c in clips if (project.wavs_48k / c.filename).exists()]
        rvc_out_dir = out_voice_dir if want_talknet else Path(model_manager.config.rvc_models_dir)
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
            ),
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        result_info["rvc_model"] = str(rvc_pth)
        result_info["rvc_index"] = str(rvc_idx) if rvc_idx else None

    if want_talknet:
        meta = {
            "name": voice_name.strip() or slug,
            "source": "trained",
            "is_singing": want_singer,
            "sample_rate": target_talknet_sr,
            "vocoder_type": "bigvgan_48k" if is_48k else "hifigan",
            "rvc_model": str(rvc_pth) if rvc_pth else None,
            "rvc_index": str(rvc_idx) if rvc_idx else None,
            "notes": f"Trained with ControllableTalkNet 2.0 ({train_cfg.mode}, {train_cfg.preset}, {target_talknet_sr // 1000} kHz)",
        }
        (out_voice_dir / "talknet2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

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

    want_talknet = train_cfg.mode in ("talknet_and_rvc", "singer_and_rvc", "talknet_only", "singer_only")
    if want_talknet:
        enabled = [c for c in clips if c.enabled]
        transcribed = [c for c in enabled if c.text.strip()]
        if not enabled or len(transcribed) < max(1, (len(enabled) + 1) // 2):
            if whisper_getter is not None:
                whisper = whisper_getter()
            else:
                from talknet2.whisper_asr import WhisperTranscriber

                whisper = WhisperTranscriber(device=dev, model_id=whisper_model or "openai/whisper-small")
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
    )

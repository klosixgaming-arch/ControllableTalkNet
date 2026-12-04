"""Plain-PyTorch, fairseq-free RVC v2 trainer (CUDA / Intel XPU / AMD ROCm / CPU) + FAISS index builder."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from talknet2.audio.io import load_audio, resample_audio
from talknet2.audio.pitch import PitchExtractor
from talknet2.device import empty_cache
from talknet2.rvc.hubert import ContentVecExtractor
from talknet2.rvc.inference import f0_to_coarse
from talknet2.rvc.models import (
    RVC_V2_CONFIGS,
    MultiPeriodDiscriminatorV2,
    SynthesizerTrnMs768NSFsid,
    slice_segments,
)

PRETRAINED_HF_REPO = "lj1995/VoiceConversionWebUI"

RVC_PRETRAINS: dict[str, dict[str, object]] = {
    "titan": {
        "id": "titan",
        "label": "TITAN Medium (Best All-Around, 48k/40k - Default)",
        "description": "High-clarity multi-speaker 48k/40k RVC v2 pretrain (blaise-tk/TITAN).",
        "sources": {
            48000: [
                ("blaise-tk/TITAN", "models/medium/48k/pretrained/G-f048k-TITAN-Medium.pth", "models/medium/48k/pretrained/D-f048k-TITAN-Medium.pth"),
                ("Politrees/RVC_resources", "pretrained/v2/48k/TITAN/G-f048k-TITAN-Medium.pth", "pretrained/v2/48k/TITAN/D-f048k-TITAN-Medium.pth"),
            ],
            40000: [
                ("blaise-tk/TITAN", "models/medium/40k/pretrained/G-f040k-TITAN-Medium.pth", "models/medium/40k/pretrained/D-f040k-TITAN-Medium.pth"),
                ("Politrees/RVC_resources", "pretrained/v2/40k/TITAN/G-f040k-TITAN-Medium.pth", "pretrained/v2/40k/TITAN/D-f040k-TITAN-Medium.pth"),
            ],
            32000: [
                ("blaise-tk/TITAN", "models/medium/32k/pretrained/G-f032k-TITAN-Medium.pth", "models/medium/32k/pretrained/D-f032k-TITAN-Medium.pth"),
                ("Politrees/RVC_resources", "pretrained/v2/32k/TITAN/G-f032k-TITAN-Medium.pth", "pretrained/v2/32k/TITAN/D-f032k-TITAN-Medium.pth"),
            ],
        },
    },
    "snowie_v31": {
        "id": "snowie_v31",
        "label": "Snowie V3.1 (Expressive Singing & Voices, 48k/40k)",
        "description": "Warm, expressive vocal pretrain tuned for singing and dynamic voices.",
        "sources": {
            48000: [
                ("Politrees/RVC_resources", "pretrained/v2/48k/Snowie/G_SnowieV3.1_48k.pth", "pretrained/v2/48k/Snowie/D_SnowieV3.1_48k.pth"),
                ("MUSTAR/SnowieV3.1-48k", "G_SnowieV3.1_48k.pth", "D_SnowieV3.1_48k.pth"),
            ],
            40000: [
                ("Politrees/RVC_resources", "pretrained/v2/40k/Snowie/G_SnowieV3.1_40k.pth", "pretrained/v2/40k/Snowie/D_SnowieV3.1_40k.pth"),
            ],
            32000: [
                ("Politrees/RVC_resources", "pretrained/v2/32k/Snowie/G_SnowieV3.1_32k.pth", "pretrained/v2/32k/Snowie/D_SnowieV3.1_32k.pth"),
            ],
        },
    },
    "klm43": {
        "id": "klm43",
        "label": "KLM 4.3 X3 (Crisp High-End Vocals, 48k/40k)",
        "description": "High-detail pretrain focused on airy consonants and pop vocals.",
        "sources": {
            48000: [
                ("Politrees/RVC_resources", "pretrained/v2/48k/KLM/G_KLM43_X3_48k.pth", "pretrained/v2/48k/KLM/D_KLM43_X3_48k.pth"),
            ],
            40000: [
                ("Politrees/RVC_resources", "pretrained/v2/40k/KLM/G_KLM43_X3_40k.pth", "pretrained/v2/40k/KLM/D_KLM43_X3_40k.pth"),
            ],
            32000: [
                ("Politrees/RVC_resources", "pretrained/v2/48k/KLM/G_KLM43_X3_48k.pth", "pretrained/v2/48k/KLM/D_KLM43_X3_48k.pth"),
            ],
        },
    },
    "ov2_super": {
        "id": "ov2_super",
        "label": "Ov2Super (Fast Convergence, 40k; TITAN at 48k)",
        "description": "Ultra-fast convergence at 40k (uses TITAN automatically when 48k is selected).",
        "fallback_pretrain": {48000: "titan"},
        "sources": {
            40000: [
                ("ORVC/Ov2Super", "f0Ov2Super40kG.pth", "f0Ov2Super40kD.pth"),
                ("Politrees/RVC_resources", "pretrained/v2/40k/Ov2/f0Ov2Super40kG.pth", "pretrained/v2/40k/Ov2/f0Ov2Super40kD.pth"),
            ],
            32000: [
                ("ORVC/Ov2Super", "f0Ov2Super32kG.pth", "f0Ov2Super32kD.pth"),
                ("Politrees/RVC_resources", "pretrained/v2/32k/Ov2/f0Ov2Super32kG.pth", "pretrained/v2/32k/Ov2/f0Ov2Super32kD.pth"),
            ],
        },
    },
    "rin_e3": {
        "id": "rin_e3",
        "label": "RIN E3 (Bright Upper Range, 40k; Snowie at 48k)",
        "description": "Crisp treble focus at 40k (uses Snowie V3.1 automatically at 48k).",
        "fallback_pretrain": {48000: "snowie_v31", 32000: "snowie_v31"},
        "sources": {
            40000: [
                ("MUSTAR/RIN_E3", "RIN_E3_G.pth", "RIN_E3_D.pth"),
                ("Politrees/RVC_resources", "pretrained/v2/40k/RIN_E/G_RIN_E3.pth", "pretrained/v2/40k/RIN_E/D_RIN_E3.pth"),
            ],
        },
    },
    "default": {
        "id": "default",
        "label": "Stock RVC v2 Official (f0G48k / f0G40k)",
        "description": "Original lj1995 RVC v2 base weights.",
        "sources": {
            48000: [
                (PRETRAINED_HF_REPO, "pretrained_v2/f0G48k.pth", "pretrained_v2/f0D48k.pth"),
                ("Politrees/RVC_resources", "pretrained/v2/48k/Default/f0G48k.pth", "pretrained/v2/48k/Default/f0D48k.pth"),
            ],
            40000: [
                (PRETRAINED_HF_REPO, "pretrained_v2/f0G40k.pth", "pretrained_v2/f0D40k.pth"),
                ("Politrees/RVC_resources", "pretrained/v2/40k/Default/f0G40k.pth", "pretrained/v2/40k/Default/f0D40k.pth"),
            ],
            32000: [
                (PRETRAINED_HF_REPO, "pretrained_v2/f0G32k.pth", "pretrained_v2/f0D32k.pth"),
            ],
        },
    },
}


def list_rvc_pretrains() -> list[dict[str, str]]:
    return [
        {"id": str(v["id"]), "label": str(v["label"]), "description": str(v["description"])}
        for v in RVC_PRETRAINS.values()
    ]


@dataclass
class RVCTrainConfig:
    sample_rate: int = 48000  # 48000 (default studio) or 40000
    epochs: int = 250
    batch_size: int = 4
    learning_rate: float = 1e-4
    save_every_epochs: int = 30
    use_pretrained: bool = True
    build_index: bool = True
    auto_stop: bool = True
    patience: int = 60
    min_epochs: int = 80
    pretrain: str = "titan"
    resume: bool = False


def download_rvc_pretrained(sample_rate: int, cache_dir: Path, pretrain: str = "titan") -> tuple[Path, Path, str]:
    """Download RVC v2 pretrained G and D weights (with mirror and stock fallback)."""
    from huggingface_hub import hf_hub_download

    norm_sr = 48000 if sample_rate >= 48000 else (32000 if sample_rate <= 32000 else 40000)
    key = pretrain if pretrain in RVC_PRETRAINS else "titan"
    spec = RVC_PRETRAINS[key]
    fb_map = spec.get("fallback_pretrain")
    if isinstance(fb_map, dict) and norm_sr in fb_map:
        key = str(fb_map[norm_sr])
        spec = RVC_PRETRAINS[key]

    candidates = list(spec.get("sources", {}).get(norm_sr, []))  # type: ignore[union-attr]
    if key != "default":
        for item in RVC_PRETRAINS["default"]["sources"].get(norm_sr, []):  # type: ignore[index]
            candidates.append((item, "default"))

    # Normalize entries cleanly into (pretrain_key, repo, g_file, d_file)
    attempts: list[tuple[str, str, str, str]] = []
    for c in candidates:
        if isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], tuple):
            repo, gf, df = c[0]
            attempts.append((str(c[1]), repo, gf, df))
        else:
            repo, gf, df = c  # type: ignore[misc]
            attempts.append((key, repo, gf, df))

    last_err: Optional[Exception] = None
    for pkey, repo, gf, df in attempts:
        assets = cache_dir / "assets" / ("rvc_pretrains/" + pkey if pkey != "default" else "")
        assets.mkdir(parents=True, exist_ok=True)
        try:
            g_path = Path(hf_hub_download(repo, gf, local_dir=str(assets)))
            d_path = Path(hf_hub_download(repo, df, local_dir=str(assets)))
            return g_path, d_path, pkey
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download RVC v2 pretrain '{pretrain}': {last_err}")


def _linear_spectrogram(
    y: torch.Tensor, n_fft: int, hop_size: int, win_size: int
) -> torch.Tensor:
    pad = (n_fft - hop_size) // 2
    y = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    win = torch.hann_window(win_size, device=y.device)
    spec_c = torch.stft(
        y.float(),
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=win,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    return torch.sqrt(torch.view_as_real(spec_c).pow(2).sum(-1) + 1e-6)


def _spec_to_mel(
    spec: torch.Tensor, sr: int, n_fft: int, n_mels: int = 128, fmin: float = 0.0, fmax: Optional[float] = None
) -> torch.Tensor:
    fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    fb_t = torch.from_numpy(fb).to(device=spec.device, dtype=spec.dtype)
    mel = torch.matmul(fb_t, spec)
    return torch.log(torch.clamp(mel, min=1e-5))


def _kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    z_p, logs_q, m_p, logs_p, z_mask = z_p.float(), logs_q.float(), m_p.float(), logs_p.float(), z_mask.float()
    kl = logs_p - logs_q - 0.5 + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    return torch.sum(kl * z_mask) / torch.sum(z_mask).clamp(min=1.0)


def _feature_loss(fmap_r, fmap_g):
    loss = torch.tensor(0.0, device=fmap_r[0][0].device)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl.detach() - gl))
    return loss * 2.0


def _disc_loss(dr_list, dg_list):
    loss = torch.tensor(0.0, device=dr_list[0].device)
    for dr, dg in zip(dr_list, dg_list):
        loss = loss + torch.mean((1.0 - dr) ** 2) + torch.mean(dg ** 2)
    return loss


def _gen_loss(dg_list):
    loss = torch.tensor(0.0, device=dg_list[0].device)
    for dg in dg_list:
        loss = loss + torch.mean((1.0 - dg) ** 2)
    return loss


class _RVCSliceDataset(Dataset):
    def __init__(self, items: list[dict], hop_size: int, segment_frames: int = 32):
        self.items = items
        self.hop_size = hop_size
        self.segment_frames = segment_frames

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        spec = torch.from_numpy(it["spec"])  # [1025, T]
        wav = torch.from_numpy(it["wav"])  # [1, T * hop]
        phone = torch.from_numpy(it["phone"])  # [T, 768]
        pitch = torch.from_numpy(it["pitch"])  # [T]
        pitchf = torch.from_numpy(it["pitchf"])  # [T]

        t_min = min(spec.shape[1], phone.shape[0], pitch.shape[0], wav.shape[1] // self.hop_size)
        if t_min < self.segment_frames:
            pad_f = self.segment_frames - t_min
            spec = F.pad(spec[:, :t_min], (0, pad_f))
            phone = F.pad(phone[:t_min], (0, 0, 0, pad_f))
            pitch = F.pad(pitch[:t_min], (0, pad_f))
            pitchf = F.pad(pitchf[:t_min], (0, pad_f))
            wav = F.pad(wav[:, : t_min * self.hop_size], (0, pad_f * self.hop_size))
            t_min = self.segment_frames
        else:
            spec = spec[:, :t_min]
            phone = phone[:t_min]
            pitch = pitch[:t_min]
            pitchf = pitchf[:t_min]
            wav = wav[:, : t_min * self.hop_size]

        # Cap per-item length to ~4s (400 frames) for memory stability on shared-memory Intel/AMD laptops
        max_f = 400
        if t_min > max_f:
            st = int(np.random.randint(0, t_min - max_f + 1))
            spec = spec[:, st : st + max_f]
            phone = phone[st : st + max_f]
            pitch = pitch[st : st + max_f]
            pitchf = pitchf[st : st + max_f]
            wav = wav[:, st * self.hop_size : (st + max_f) * self.hop_size]
            t_min = max_f

        return spec, wav, phone, pitch, pitchf, t_min


def _collate_rvc(batch):
    max_spec = max(x[0].shape[1] for x in batch)
    max_wav = max(x[1].shape[1] for x in batch)
    b = len(batch)
    spec_ch = batch[0][0].shape[0]
    phone_dim = batch[0][2].shape[1]

    specs = torch.zeros(b, spec_ch, max_spec, dtype=torch.float32)
    wavs = torch.zeros(b, 1, max_wav, dtype=torch.float32)
    phones = torch.zeros(b, max_spec, phone_dim, dtype=torch.float32)
    pitches = torch.zeros(b, max_spec, dtype=torch.long)
    pitchfs = torch.zeros(b, max_spec, dtype=torch.float32)
    lengths = torch.zeros(b, dtype=torch.long)

    for i, (sp, wv, ph, pi, pf, L) in enumerate(batch):
        specs[i, :, :L] = sp
        wavs[i, :, : wv.shape[1]] = wv
        phones[i, :L, :] = ph
        pitches[i, :L] = pi
        pitchfs[i, :L] = pf
        lengths[i] = L
    return specs, wavs, phones, pitches, pitchfs, lengths


def build_faiss_index(all_phones_50hz: list[np.ndarray], out_index_path: Path) -> Optional[Path]:
    """Build RVC FAISS index cleanly from extracted 50 Hz ContentVec features."""
    if not all_phones_50hz:
        return None
    import faiss

    big_npy = np.concatenate(all_phones_50hz, axis=0).astype(np.float32)
    np.random.shuffle(big_npy)
    n_vecs, dim = big_npy.shape
    if n_vecs < 16:
        return None

    out_index_path.parent.mkdir(parents=True, exist_ok=True)
    if n_vecs < 4096:
        index = faiss.IndexFlatL2(dim)
        index.add(big_npy)
    else:
        n_ivf = max(4, min(int(16 * np.sqrt(n_vecs)), n_vecs // 40))
        index = faiss.index_factory(dim, f"IVF{n_ivf},Flat")
        index.train(big_npy)
        for i in range(0, n_vecs, 8192):
            index.add(big_npy[i : i + 8192])
    faiss.write_index(index, str(out_index_path))
    return out_index_path


def export_rvc_inference_checkpoint(
    net_g: SynthesizerTrnMs768NSFsid,
    cfg: list,
    sr: int,
    out_pth: Path,
    info: str = "ControllableTalkNet 2.0 RVC v2",
) -> Path:
    """Atomically export standard RVC v2 inference .pth compatible with ControllableTalkNet 2.0, RVC WebUI, and Applio."""
    out_pth.parent.mkdir(parents=True, exist_ok=True)
    tmp_pth = out_pth.with_suffix(".pth.tmp")
    raw_sd = net_g.state_dict()
    weight = {
        k: v.detach().cpu().half()
        for k, v in raw_sd.items()
        if not k.startswith("enc_q.")
    }
    sr_str = f"{sr // 1000}k"
    payload = {
        "weight": weight,
        "config": list(cfg),
        "info": info,
        "sr": sr_str,
        "f0": 1,
        "version": "v2",
    }
    with open(tmp_pth, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp_pth.replace(out_pth)
    return out_pth


def _save_rvc_resume_checkpoint(
    resume_path: Path,
    epoch: int,
    best_mel: float,
    best_epoch: int,
    ema_mel: Optional[float],
    sr: int,
    pretrain: str,
    net_g: SynthesizerTrnMs768NSFsid,
    net_d: MultiPeriodDiscriminatorV2,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    sched_g,
    sched_d,
) -> None:
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = resume_path.with_suffix(".pt.tmp")
    payload = {
        "epoch": int(epoch),
        "best_mel": float(best_mel),
        "best_epoch": int(best_epoch),
        "ema_mel": float(ema_mel) if ema_mel is not None else None,
        "sr": int(sr),
        "pretrain": str(pretrain),
        "net_g": {k: v.detach().cpu() for k, v in net_g.state_dict().items()},
        "net_d": {k: v.detach().cpu() for k, v in net_d.state_dict().items()},
        "opt_g": opt_g.state_dict(),
        "opt_d": opt_d.state_dict(),
        "sched_g": sched_g.state_dict(),
        "sched_d": sched_d.state_dict(),
    }
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(resume_path)
    try:
        import json

        meta_p = resume_path.with_name("rvc_resume_meta.json")
        meta_p.write_text(
            json.dumps(
                {
                    "epoch": int(epoch),
                    "best_mel": round(float(best_mel), 4),
                    "best_epoch": int(best_epoch),
                    "sr": int(sr),
                    "pretrain": str(pretrain),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def train_rvc_v2(
    audio_paths: list[Path],
    output_dir: Path,
    voice_name: str,
    device: torch.device | str,
    cache_dir: Path,
    train_cfg: RVCTrainConfig = RVCTrainConfig(),
    progress_cb: Optional[Callable[[dict], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stop_early_event: Optional[threading.Event] = None,
    resume_path: Optional[Path] = None,
) -> tuple[Path, Optional[Path]]:
    """
    End-to-end RVC v2 training on native/48kHz audio clips (no transcripts required!).
    Works on NVIDIA CUDA, Intel Arc XPU, AMD ROCm, and CPU.
    Returns (pth_path, index_path).
    """
    dev = torch.device(device)
    sr = 48000 if train_cfg.sample_rate >= 48000 else (32000 if train_cfg.sample_rate <= 32000 else 40000)
    cfg = list(RVC_V2_CONFIGS[sr])
    hop_size = int(np.prod(cfg[12]))  # 400 for 40k, 480 for 48k, 320 for 32k
    n_fft = 2048 if sr >= 40000 else 1024
    win_size = n_fft
    segment_frames = int(cfg[1])  # 32

    def emit(stage: str, msg: str, **extra):
        if progress_cb:
            progress_cb({"stage": stage, "message": msg, **extra})

    emit("rvc_prep", f"Extracting ContentVec + RMVPE features from {len(audio_paths)} clips at {sr} Hz...")
    pe = PitchExtractor(device=dev, cache_dir=cache_dir)
    rmvpe = pe.get_rmvpe()
    cv = ContentVecExtractor(device=dev)

    items: list[dict] = []
    all_phones_50hz: list[np.ndarray] = []

    for i, ap in enumerate(audio_paths):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user")
        wav_sr, _ = load_audio(ap, target_sr=sr, mono=True)
        if len(wav_sr) < hop_size * (segment_frames + 2):
            continue
        wav_16k = resample_audio(wav_sr, sr, 16000)

        # ContentVec 50 Hz -> 100 Hz
        ph50 = cv.extract_features(wav_16k, 16000, version="v2")  # [1, T50, 768]
        all_phones_50hz.append(ph50[0].detach().cpu().numpy().astype(np.float32))
        ph100 = F.interpolate(ph50.permute(0, 2, 1), scale_factor=2.0).permute(0, 2, 1)[0].detach().cpu().numpy()

        # RMVPE 100 Hz F0
        f0_100, _, _ = rmvpe.infer_from_audio_16k(wav_16k, thred=0.03)
        coarse = f0_to_coarse(f0_100)

        # Linear spec at target sr
        wav_t = torch.from_numpy(wav_sr).unsqueeze(0).to(dev)
        spec = _linear_spectrogram(wav_t, n_fft, hop_size, win_size)[0].detach().cpu().numpy()

        items.append(
            {
                "spec": spec.astype(np.float32),
                "wav": wav_sr[None, :].astype(np.float32),
                "phone": ph100.astype(np.float32),
                "pitch": coarse.astype(np.int64),
                "pitchf": f0_100.astype(np.float32),
            }
        )
        if (i + 1) % max(1, len(audio_paths) // 10) == 0:
            emit("rvc_prep", f"Prepared {i + 1}/{len(audio_paths)} clips", progress=(i + 1) / len(audio_paths))

    if not items:
        raise RuntimeError("No valid audio clips (>= 0.4s) available for RVC training.")

    # Free feature extractors before training to maximize memory headroom
    del rmvpe, pe, cv
    empty_cache(dev)

    # Build FAISS index first
    index_path: Optional[Path] = None
    if train_cfg.build_index:
        emit("rvc_index", "Building FAISS retrieval index...")
        index_path = build_faiss_index(all_phones_50hz, output_dir / f"{voice_name}_rvc.index")

    # Initialize Generator & Discriminator
    net_g = SynthesizerTrnMs768NSFsid(*cfg, in_channels=768).to(dev)
    net_d = MultiPeriodDiscriminatorV2().to(dev)
    opt_g = torch.optim.AdamW(net_g.parameters(), lr=train_cfg.learning_rate, betas=(0.8, 0.99), eps=1e-9)
    opt_d = torch.optim.AdamW(net_d.parameters(), lr=train_cfg.learning_rate, betas=(0.8, 0.99), eps=1e-9)
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=0.999875)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=0.999875)

    start_epoch = 1
    target_epochs = int(train_cfg.epochs)
    best_mel = float("inf")
    best_epoch = 1
    best_g_sd: Optional[dict[str, torch.Tensor]] = None
    ema_mel: Optional[float] = None
    used_pretrain = str(train_cfg.pretrain or "titan")
    resumed_ok = False

    if train_cfg.resume and resume_path is not None and resume_path.exists():
        try:
            r_ckpt = torch.load(resume_path, map_location=dev, weights_only=False)
            if int(r_ckpt.get("sr", 0)) == sr:
                net_g.load_state_dict(r_ckpt["net_g"], strict=True)
                net_d.load_state_dict(r_ckpt["net_d"], strict=True)
                opt_g.load_state_dict(r_ckpt["opt_g"])
                opt_d.load_state_dict(r_ckpt["opt_d"])
                if "sched_g" in r_ckpt:
                    sched_g.load_state_dict(r_ckpt["sched_g"])
                if "sched_d" in r_ckpt:
                    sched_d.load_state_dict(r_ckpt["sched_d"])
                start_epoch = int(r_ckpt["epoch"]) + 1
                best_mel = float(r_ckpt.get("best_mel", best_mel))
                best_epoch = int(r_ckpt.get("best_epoch", 1))
                ema_mel = r_ckpt.get("ema_mel")
                used_pretrain = str(r_ckpt.get("pretrain", used_pretrain))
                best_g_sd = {k: v.detach().cpu().clone() for k, v in net_g.state_dict().items()}
                if start_epoch > target_epochs:
                    target_epochs = start_epoch + max(80, target_epochs // 2)
                resumed_ok = True
                emit("rvc_init", f"Resuming RVC v2 training from epoch {start_epoch - 1} (best mel={best_mel:.2f}, pretrain={used_pretrain}) -> target {target_epochs} epochs.")
        except Exception as exc:
            emit("rvc_warn", f"Could not load resume checkpoint ({exc}); starting fresh from pretrain.")
            resumed_ok = False

    if not resumed_ok and train_cfg.use_pretrained:
        emit("rvc_init", f"Loading pretrained RVC v2 weights ({used_pretrain}, {sr // 1000}k)...")
        g_pre, d_pre, actual_pkey = download_rvc_pretrained(sr, cache_dir, pretrain=used_pretrain)
        used_pretrain = actual_pkey
        g_ckpt = torch.load(g_pre, map_location=dev, weights_only=False)
        d_ckpt = torch.load(d_pre, map_location=dev, weights_only=False)
        net_g.load_state_dict(g_ckpt["model"] if "model" in g_ckpt else g_ckpt, strict=True)
        net_d.load_state_dict(d_ckpt["model"] if "model" in d_ckpt else d_ckpt, strict=True)

    ds = _RVCSliceDataset(items, hop_size=hop_size, segment_frames=segment_frames)
    cur_bs = max(1, min(int(train_cfg.batch_size), len(ds)))
    dl = DataLoader(ds, batch_size=cur_bs, shuffle=True, collate_fn=_collate_rvc, drop_last=False)

    net_g.train()
    net_d.train()
    out_pth = output_dir / f"{voice_name}_rvc.pth"
    global_step = 0
    warm_ep = min(5, max(1, target_epochs // 10))
    min_ep = min(int(train_cfg.min_epochs), max(10, target_epochs // 2))
    rvc_patience = max(10, int(train_cfg.patience))

    last_completed_epoch = start_epoch - 1
    for epoch in range(start_epoch, target_epochs + 1):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user")
        if stop_early_event and stop_early_event.is_set():
            emit(
                "rvc_train",
                f"RVC Stop Early requested; restoring best checkpoint (epoch {best_epoch}, mel={best_mel:.2f}).",
            )
            break

        ep_g_loss, ep_d_loss, ep_mel_loss, n_batches = 0.0, 0.0, 0.0, 0
        for specs, wavs, phones, pitches, pitchfs, lengths in dl:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Training cancelled by user")

            try:
                specs = specs.to(dev)
                wavs = wavs.to(dev)
                phones = phones.to(dev)
                pitches = pitches.to(dev)
                pitchfs = pitchfs.to(dev)
                lengths = lengths.to(dev)
                sids = torch.zeros(specs.size(0), dtype=torch.long, device=dev)

                y_hat, ids_slice, _, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
                    phones, lengths, pitches, pitchfs, specs, lengths, sids
                )
                y_slice = slice_segments(wavs, ids_slice * hop_size, segment_frames * hop_size)

                min_w = min(y_slice.shape[-1], y_hat.shape[-1])
                y_slice = y_slice[..., :min_w]
                y_hat = y_hat[..., :min_w]

                # 1) Discriminator step
                opt_d.zero_grad(set_to_none=True)
                y_d_r, y_d_g, _, _ = net_d(y_slice, y_hat.detach())
                loss_d = _disc_loss(y_d_r, y_d_g)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0)
                opt_d.step()

                # 2) Generator step
                opt_g.zero_grad(set_to_none=True)
                y_d_r, y_d_g, fmap_r, fmap_g = net_d(y_slice, y_hat)

                mel_real = _spec_to_mel(_linear_spectrogram(y_slice.squeeze(1), n_fft, hop_size, win_size), sr, n_fft)
                mel_fake = _spec_to_mel(_linear_spectrogram(y_hat.squeeze(1), n_fft, hop_size, win_size), sr, n_fft)
                t_m = min(mel_real.shape[-1], mel_fake.shape[-1])
                loss_mel = F.l1_loss(mel_fake[..., :t_m], mel_real[..., :t_m]) * 45.0
                loss_kl = _kl_loss(z_p, logs_q, m_p, logs_p, z_mask)
                loss_fm = _feature_loss(fmap_r, fmap_g)
                loss_adv = _gen_loss(y_d_g)
                loss_g = loss_adv + loss_fm + loss_mel + loss_kl
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(net_g.parameters(), 10.0)
                opt_g.step()

                ep_g_loss += float(loss_g.item())
                ep_d_loss += float(loss_d.item())
                ep_mel_loss += float(loss_mel.item())
                n_batches += 1
                global_step += 1
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    opt_g.zero_grad(set_to_none=True)
                    opt_d.zero_grad(set_to_none=True)
                    empty_cache(dev)
                    if cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        dl = DataLoader(ds, batch_size=cur_bs, shuffle=True, collate_fn=_collate_rvc, drop_last=False)
                    emit("rvc_warn", f"OOM during RVC training; lowered batch size to {cur_bs} and cleared cache.")
                    continue
                raise

        sched_g.step()
        sched_d.step()
        last_completed_epoch = epoch

        avg_mel = ep_mel_loss / max(n_batches, 1)
        ema_mel = avg_mel if ema_mel is None else (0.75 * ema_mel + 0.25 * avg_mel)
        if n_batches > 0 and (epoch >= warm_ep or best_g_sd is None):
            if ema_mel < best_mel - 1e-4 or best_g_sd is None:
                best_mel = ema_mel
                best_epoch = epoch
                best_g_sd = {k: v.detach().cpu().clone() for k, v in net_g.state_dict().items()}

        no_improve = max(0, epoch - best_epoch) if epoch >= warm_ep else 0
        cur_lr = float(opt_g.param_groups[0]["lr"])

        emit(
            "rvc_train",
            f"RVC Ep {epoch}/{target_epochs} | mel={avg_mel:.2f} | smooth={ema_mel:.2f} (best={best_mel:.2f}@{best_epoch}) | G={ep_g_loss / max(n_batches, 1):.2f} | D={ep_d_loss / max(n_batches, 1):.2f}",
            epoch=epoch,
            total_epochs=target_epochs,
            progress=epoch / target_epochs,
            loss=round(avg_mel, 4),
            val_loss=round(ema_mel, 4),
            best_loss=round(best_mel, 4),
            best_epoch=best_epoch,
            lr=cur_lr,
            patience=no_improve,
            max_patience=rvc_patience if (train_cfg.auto_stop and target_epochs >= 40) else None,
            loss_g=round(ep_g_loss / max(n_batches, 1), 4),
            loss_d=round(ep_d_loss / max(n_batches, 1), 4),
        )

        if epoch % train_cfg.save_every_epochs == 0:
            export_rvc_inference_checkpoint(net_g, cfg, sr, out_pth)
            if resume_path is not None:
                _save_rvc_resume_checkpoint(
                    resume_path, epoch, best_mel, best_epoch, ema_mel, sr, used_pretrain,
                    net_g, net_d, opt_g, opt_d, sched_g, sched_d,
                )

        if train_cfg.auto_stop and target_epochs >= 40 and epoch >= min_ep and no_improve >= rvc_patience:
            emit(
                "rvc_train",
                f"RVC converged! Best smoothed mel={best_mel:.2f} at epoch {best_epoch}. Exporting best weights.",
            )
            break

    if resume_path is not None and last_completed_epoch >= start_epoch:
        _save_rvc_resume_checkpoint(
            resume_path, last_completed_epoch, best_mel, best_epoch, ema_mel, sr, used_pretrain,
            net_g, net_d, opt_g, opt_d, sched_g, sched_d,
        )

    if best_g_sd is not None:
        net_g.load_state_dict(best_g_sd)
    export_rvc_inference_checkpoint(net_g, cfg, sr, out_pth)

    del net_d, opt_g, opt_d, best_g_sd
    empty_cache(dev)
    emit("rvc_done", f"Saved RVC model to {out_pth.name}", progress=1.0)
    return out_pth, index_path

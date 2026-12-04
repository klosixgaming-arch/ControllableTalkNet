"""Speaker-specific HiFi-GAN vocoder fine-tuning on TalkNet predicted mel spectrograms."""

from __future__ import annotations

import itertools
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from talknet2.device import empty_cache
from talknet2.model_manager import ModelManager
from talknet2.models.hifigan import (
    AttrDict,
    Generator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    discriminator_loss,
    feature_loss,
    generator_loss,
    mel_spectrogram,
)
from talknet2.models.hifigan_configs import HIFIGAN_CONFIGS
from talknet2.models.talknet import TalkNetSpect


class _HiFiGANPairDataset(Dataset):
    """Dataset of precomputed (pred_mel, real_22k_wav) pairs yielding random aligned 32-frame crops."""

    def __init__(
        self,
        pairs: list[tuple[torch.Tensor, torch.Tensor]],
        segment_frames: int = 32,
        hop_size: int = 256,
        repeats: int = 1,
    ):
        self.pairs = pairs
        self.segment_frames = int(segment_frames)
        self.hop_size = int(hop_size)
        self.repeats = max(1, int(repeats))

    def __len__(self) -> int:
        return len(self.pairs) * self.repeats

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        mel, wav = self.pairs[idx % len(self.pairs)]
        t_mel = int(mel.shape[-1])
        max_start = max(0, t_mel - self.segment_frames)
        start_f = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
        m_seg = mel[:, start_f : start_f + self.segment_frames]
        w_start = start_f * self.hop_size
        w_end = (start_f + self.segment_frames) * self.hop_size
        y_seg = wav[w_start:w_end].unsqueeze(0)
        return m_seg, y_seg


def _load_pretrained_discriminators(
    mpd: MultiPeriodDiscriminator,
    msd: MultiScaleDiscriminator,
    model_manager: ModelManager,
    emit: Callable[..., None],
) -> bool:
    """Attempt to initialize MPD/MSD from hifigan_universal_do for stable speaker fine-tuning."""
    try:
        do_path = model_manager.ensure_shared_asset("hifigan_universal_do")
        ckpt = torch.load(do_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "mpd" in ckpt and "msd" in ckpt:
            mpd.load_state_dict(ckpt["mpd"], strict=False)
            msd.load_state_dict(ckpt["msd"], strict=False)
            emit("hifigan_init", f"Loaded pretrained MPD/MSD discriminators from {do_path.name}.")
            return True
    except Exception as exc:
        emit("hifigan_init", f"Using freshly initialized MPD/MSD discriminators with 3-epoch warmup ({exc}).")
    return False


def finetune_speaker_hifigan(
    samples: list[dict[str, Any]],
    spect_model: TalkNetSpect,
    out_voice_dir: Path,
    model_manager: ModelManager,
    device: torch.device | str,
    epochs: int = 40,
    batch_size: int = 8,
    lr: float = 1e-4,
    progress_cb: Optional[Callable[[dict], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stop_early_event: Optional[threading.Event] = None,
) -> Path:
    """Fine-tune universal HiFi-GAN Generator on TalkNet predicted mels paired with real 22.05 kHz voice clips."""
    dev = torch.device(device)
    out_voice_dir = Path(out_voice_dir)
    out_voice_dir.mkdir(parents=True, exist_ok=True)
    h = AttrDict(dict(HIFIGAN_CONFIGS["config_v1"]))
    hop_size = int(h.hop_size)
    seg_frames = 32

    def emit(stage: str, msg: str, **extra: Any) -> None:
        if progress_cb:
            progress_cb({"stage": stage, "message": msg, **extra})

    emit("hifigan_prep", f"Generating predicted TalkNet mel spectrograms for {len(samples)} clips...")
    spect_model.to(dev).eval()
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for s in samples:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Training cancelled by user")
            toks_t = torch.tensor(s["tokens"], dtype=torch.long, device=dev).unsqueeze(0)
            durs_t = torch.as_tensor(s["durs"], dtype=torch.long, device=dev).view(1, -1)
            f0_t = torch.as_tensor(s["f0"], dtype=torch.float32, device=dev).view(1, -1)
            pred_mel = spect_model.force_spectrogram(tokens=toks_t, durs=durs_t, f0=f0_t)[0].detach().cpu().float()
            t_mel = int(pred_mel.shape[-1])
            if t_mel < seg_frames:
                continue
            wav_np = np.asarray(s["audio"], dtype=np.float32).reshape(-1)
            target_len = t_mel * hop_size
            if len(wav_np) < target_len:
                wav_np = np.pad(wav_np, (0, target_len - len(wav_np)))
            else:
                wav_np = wav_np[:target_len]
            pairs.append((pred_mel, torch.from_numpy(wav_np).float()))

    if not pairs:
        raise RuntimeError("No clips long enough (>= 0.37s) for HiFi-GAN speaker fine-tuning.")

    # Target ~160 crops per epoch so small 4-minute datasets take plenty of gradient steps
    repeats = max(1, min(8, (160 + len(pairs) - 1) // len(pairs)))
    eff_bs = max(1, min(int(batch_size), len(pairs) * repeats))
    ds = _HiFiGANPairDataset(pairs, segment_frames=seg_frames, hop_size=hop_size, repeats=repeats)
    dl = DataLoader(ds, batch_size=eff_bs, shuffle=True, drop_last=len(ds) >= eff_bs)

    gen = Generator(h).to(dev)
    base_g = model_manager.ensure_shared_asset("hifigan_universal_g")
    ckpt_g = torch.load(base_g, map_location="cpu", weights_only=False)
    sd_g = ckpt_g["generator"] if isinstance(ckpt_g, dict) and "generator" in ckpt_g else ckpt_g
    gen.load_state_dict(sd_g, strict=True)

    mpd = MultiPeriodDiscriminator().to(dev)
    msd = MultiScaleDiscriminator().to(dev)
    has_pretrained_d = _load_pretrained_discriminators(mpd, msd, model_manager, emit)
    warmup_epochs = 0 if has_pretrained_d else 3

    opt_g = torch.optim.AdamW(gen.parameters(), lr=float(lr), betas=(0.8, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(
        itertools.chain(mpd.parameters(), msd.parameters()),
        lr=float(lr),
        betas=(0.8, 0.99),
        weight_decay=0.0,
    )
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=0.985)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=0.985)

    best_score = float("inf")
    best_epoch = 1
    best_sd: Optional[dict[str, torch.Tensor]] = None
    ema_mel: Optional[float] = None
    total_ep = max(1, int(epochs))

    emit(
        "hifigan_finetune",
        f"Fine-tuning Speaker HiFi-GAN on {len(pairs)} clips ({repeats}x crops/ep, bs={eff_bs}, lr={lr:.1e})...",
    )

    for epoch in range(1, total_ep + 1):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user")
        if stop_early_event and stop_early_event.is_set():
            emit("hifigan_finetune", f"Stop Early requested; restoring best HiFi-GAN checkpoint (epoch {best_epoch}).")
            break

        gen.train()
        mpd.train()
        msd.train()

        mel_tot, g_tot, d_tot, steps = 0.0, 0.0, 0.0, 0
        adv_scale = 0.0 if epoch <= warmup_epochs else 1.0

        for m_seg, y_seg in dl:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Training cancelled by user")

            m_seg = m_seg.to(dev).float()
            y_seg = y_seg.to(dev).float()
            y_mel = mel_spectrogram(
                y_seg.squeeze(1),
                int(h.n_fft),
                int(h.num_mels),
                int(h.sampling_rate),
                int(h.hop_size),
                int(h.win_size),
                int(h.fmin),
                int(h.fmax),
            )

            # 1) Discriminator step
            y_g_hat = gen(m_seg)
            y_g_hat_mel = mel_spectrogram(
                y_g_hat.squeeze(1),
                int(h.n_fft),
                int(h.num_mels),
                int(h.sampling_rate),
                int(h.hop_size),
                int(h.win_size),
                int(h.fmin),
                int(h.fmax),
            )

            opt_d.zero_grad(set_to_none=True)
            y_df_hat_r, y_df_hat_g, _, _ = mpd(y_seg, y_g_hat.detach())
            y_ds_hat_r, y_ds_hat_g, _, _ = msd(y_seg, y_g_hat.detach())
            loss_d = discriminator_loss(y_df_hat_r, y_df_hat_g) + discriminator_loss(y_ds_hat_r, y_ds_hat_g)
            if not (torch.isnan(loss_d) or torch.isinf(loss_d)):
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(itertools.chain(mpd.parameters(), msd.parameters()), 5.0)
                opt_d.step()

            # 2) Generator step
            opt_g.zero_grad(set_to_none=True)
            loss_mel = F.l1_loss(y_g_hat_mel, y_mel)
            loss_mel_scaled = loss_mel * 45.0
            if adv_scale > 0.0:
                _, y_df_hat_g2, fmap_f_r, fmap_f_g = mpd(y_seg, y_g_hat)
                _, y_ds_hat_g2, fmap_s_r, fmap_s_g = msd(y_seg, y_g_hat)
                loss_fm = feature_loss(fmap_f_r, fmap_f_g) + feature_loss(fmap_s_r, fmap_s_g)
                loss_gen = generator_loss(y_df_hat_g2) + generator_loss(y_ds_hat_g2)
                loss_g = loss_mel_scaled + adv_scale * (loss_fm + loss_gen)
            else:
                loss_g = loss_mel_scaled

            if not (torch.isnan(loss_g) or torch.isinf(loss_g)):
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 5.0)
                opt_g.step()
                mel_tot += float(loss_mel.item())
                g_tot += float(loss_g.item())
                d_tot += float(loss_d.item()) if not torch.isnan(loss_d) else 0.0
                steps += 1

        sched_g.step()
        sched_d.step()

        avg_mel = mel_tot / max(1, steps)
        avg_g = g_tot / max(1, steps)
        avg_d = d_tot / max(1, steps)
        ema_mel = avg_mel if ema_mel is None else (0.75 * ema_mel + 0.25 * avg_mel)

        if steps > 0 and (epoch > warmup_epochs or total_ep <= warmup_epochs):
            if ema_mel < best_score - 1e-4 or best_sd is None:
                best_score = ema_mel
                best_epoch = epoch
                best_sd = {k: v.detach().cpu().clone() for k, v in gen.state_dict().items()}

        cur_lr = float(opt_g.param_groups[0]["lr"])
        emit(
            "hifigan_finetune",
            f"HiFi-GAN Ep {epoch}/{total_ep} | mel={avg_mel:.4f} | G={avg_g:.2f} | D={avg_d:.2f} | best={best_score:.4f}@{best_epoch}",
            epoch=epoch,
            total_epochs=total_ep,
            progress=epoch / total_ep,
            loss=round(avg_mel, 5),
            val_loss=round(ema_mel, 5),
            best_loss=round(best_score, 5) if best_sd is not None else None,
            best_epoch=best_epoch if best_sd is not None else None,
            lr=cur_lr,
        )

    final_sd = best_sd if best_sd is not None else {k: v.detach().cpu().clone() for k, v in gen.state_dict().items()}
    out_path = out_voice_dir / "hifiganmodel"
    tmp_path = out_voice_dir / "hifiganmodel.tmp"
    torch.save({"generator": final_sd}, tmp_path)
    tmp_path.replace(out_path)

    del gen, mpd, msd, opt_g, opt_d, pairs, ds, dl
    empty_cache(dev)
    emit(
        "hifigan_finetune",
        f"Saved speaker fine-tuned HiFi-GAN ({out_path.name}, best mel={best_score:.4f}@ep{best_epoch}).",
        progress=1.0,
    )
    return out_path

"""Unified GPU/XPU/CPU pitch extraction (RMVPE default, optional FCPE, legacy torchcrepe)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.signal import savgol_filter

from talknet2.audio.io import resample_audio
from talknet2.models.rmvpe import RMVPE


@dataclass
class PitchResult:
    f0_voiced: np.ndarray  # [T] Hz with 0.0 for unvoiced/silent frames (exact TalkNet 22050/256 grid)
    f0_raw: np.ndarray  # [T] Hz continuous (without silence gating, useful for reference analysis)
    confidence: np.ndarray  # [T] 0..1
    extractor: str
    frame_rate_hz: float = 22050.0 / 256.0


class PitchExtractor:
    """Multi-backend vocal F0 extractor with zero TensorFlow dependencies."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        cache_dir: str | Path = ".cache",
        extra_dirs: Optional[list[Path]] = None,
    ):
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir)
        self.extra_dirs = extra_dirs or []
        self._rmvpe: Optional[RMVPE] = None
        self._fcpe = None

    def get_rmvpe(self) -> RMVPE:
        if self._rmvpe is None:
            self._rmvpe = RMVPE(device=self.device, cache_dir=self.cache_dir, extra_dirs=self.extra_dirs)
        return self._rmvpe

    def _get_fcpe(self):
        if self._fcpe is None:
            import torchfcpe

            self._fcpe = torchfcpe.spawn_bundled_infer_model(device=str(self.device))
        return self._fcpe

    @staticmethod
    def _align_to_talknet_grid(
        audio: np.ndarray,
        times_src: np.ndarray,
        f0_src: np.ndarray,
        f0_raw_src: np.ndarray,
        conf_src: np.ndarray,
        hop_length: int = 256,
        sr: int = 22050,
        audio_threshold: float = 0.0005,
        target_frames: Optional[int] = None,
        exact_pad: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate extracted F0 onto TalkNet's exact mel frame grid (86.13 fps legacy or 100.0 fps 48 kHz)."""
        if target_frames is not None:
            n_frames = max(1, int(target_frames))
            x_dst = np.arange(n_frames, dtype=np.float64) * (float(hop_length) / float(sr))
        elif exact_pad:
            n_frames = max(1, len(audio) // hop_length)
            x_dst = np.arange(n_frames, dtype=np.float64) * (float(hop_length) / float(sr))
        else:
            x_dst = np.arange(0, len(audio), hop_length, dtype=np.float64) / float(sr)
            if len(audio) % hop_length == 0:
                x_dst = np.append(x_dst, len(audio) / float(sr))

        # Interpolate raw continuous pitch cleanly, and gate voicedness separately to prevent 0-Hz slope artifacts
        voiced_src = (f0_src > 1e-3).astype(np.float64)
        f0_raw_dst = np.interp(x_dst, times_src, f0_raw_src).astype(np.float32)
        conf_dst = np.interp(x_dst, times_src, conf_src).astype(np.float32)
        voiced_dst = np.interp(x_dst, times_src, voiced_src) >= 0.5

        # Match TalkNet's exact audio amplitude silence gate
        audio_x = np.arange(0, len(audio), dtype=np.float64) / float(sr)
        audio_abs = np.interp(x_dst, audio_x, np.abs(audio))
        audio_smooth = np.convolve(audio_abs, np.array([0.25, 0.25, 0.5]), mode="same")

        f0_dst = np.where(voiced_dst & (audio_smooth >= audio_threshold), f0_raw_dst, 0.0).astype(np.float32)
        return f0_dst, f0_raw_dst, conf_dst

    def extract_talknet_f0(
        self,
        audio: np.ndarray,
        method: str = "rmvpe",
        hop_length: int = 256,
        fmin: float = 50.0,
        fmax: float = 1100.0,
        rmvpe_threshold: float = 0.03,
        sr: int = 22050,
        target_frames: Optional[int] = None,
    ) -> PitchResult:
        """Extract F0 aligned to TalkNet's exact mel frame count for 22.05 kHz (hop 256) or 48 kHz (hop 480) audio."""
        audio_f = np.asarray(audio, dtype=np.float32)
        sr = int(sr)
        hop_length = int(hop_length)
        exact_pad = sr >= 44100 and hop_length == 480
        frame_rate_hz = float(sr) / float(hop_length)
        m = (method or "rmvpe").strip().lower()

        if m == "fcpe":
            try:
                return self._extract_fcpe(
                    audio_f, hop_length, fmin, fmax, sr=sr, target_frames=target_frames, exact_pad=exact_pad
                )
            except ImportError:
                m = "rmvpe"

        if m in ("torchcrepe", "crepe", "legacy"):
            return self._extract_torchcrepe(
                audio_f,
                hop_length,
                fmin,
                fmax,
                viterbi=(m == "legacy"),
                sr=sr,
                target_frames=target_frames,
                exact_pad=exact_pad,
            )

        # Default: RMVPE (fast, singing-grade, CUDA/XPU/ROCm/MPS/CPU)
        rmvpe = self.get_rmvpe()
        f0_100hz, f0_raw_100hz, conf_100hz = rmvpe.infer_from_audio(audio_f, sr, thred=rmvpe_threshold)
        f0_100hz = np.where((f0_100hz >= fmin) & (f0_100hz <= fmax), f0_100hz, 0.0).astype(np.float32)
        times_100hz = np.arange(len(f0_100hz), dtype=np.float64) * 0.01
        f0_v, f0_r, conf = self._align_to_talknet_grid(
            audio_f,
            times_100hz,
            f0_100hz,
            f0_raw_100hz,
            conf_100hz,
            hop_length=hop_length,
            sr=sr,
            target_frames=target_frames,
            exact_pad=exact_pad,
        )
        return PitchResult(
            f0_voiced=f0_v,
            f0_raw=f0_r,
            confidence=conf,
            extractor="rmvpe",
            frame_rate_hz=frame_rate_hz,
        )

    def _extract_fcpe(
        self,
        audio: np.ndarray,
        hop_length: int,
        fmin: float,
        fmax: float,
        sr: int = 22050,
        target_frames: Optional[int] = None,
        exact_pad: bool = False,
    ) -> PitchResult:
        model = self._get_fcpe()
        audio_16k = resample_audio(audio, sr, 16000) if sr != 16000 else audio
        wav = torch.from_numpy(audio_16k).float().unsqueeze(0).unsqueeze(-1).to(self.device)
        with torch.inference_mode():
            f0_t = model.infer(
                wav,
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=fmin,
                f0_max=fmax,
                interp_uv=False,
            )
        f0_100hz = f0_t.squeeze().detach().cpu().numpy().astype(np.float32)
        conf_100hz = (f0_100hz > 0).astype(np.float32)
        times = np.arange(len(f0_100hz), dtype=np.float64) * 0.01
        f0_v, f0_r, conf = self._align_to_talknet_grid(
            audio,
            times,
            f0_100hz,
            f0_100hz,
            conf_100hz,
            hop_length=hop_length,
            sr=sr,
            target_frames=target_frames,
            exact_pad=exact_pad,
        )
        return PitchResult(
            f0_voiced=f0_v,
            f0_raw=f0_r,
            confidence=conf,
            extractor="fcpe",
            frame_rate_hz=float(sr) / float(hop_length),
        )

    def _extract_torchcrepe(
        self,
        audio: np.ndarray,
        hop_length: int,
        fmin: float,
        fmax: float,
        viterbi: bool = False,
        sr: int = 22050,
        target_frames: Optional[int] = None,
        exact_pad: bool = False,
    ) -> PitchResult:
        import torchcrepe

        # torchcrepe runs natively on cuda/xpu/mps/cpu via standard PyTorch convs
        audio_t = torch.from_numpy(audio).float().unsqueeze(0)
        decoder = torchcrepe.decode.viterbi if viterbi else torchcrepe.decode.weighted_argmax
        with torch.inference_mode():
            freq, period = torchcrepe.predict(
                audio_t,
                sr,
                hop_length=hop_length,
                fmin=fmin,
                fmax=min(fmax, 1100.0),
                model="full",
                decoder=decoder,
                return_periodicity=True,
                batch_size=256,
                device=str(self.device),
            )
            period = torchcrepe.filter.median(period, 3)

        if target_frames is not None:
            x_len = max(1, int(target_frames))
        elif exact_pad:
            x_len = max(1, len(audio) // hop_length)
        else:
            x_len = len(np.arange(0, len(audio), hop_length))

        freq_np = freq.squeeze(0).detach().cpu().numpy()[:x_len].astype(np.float32)
        conf_np = period.squeeze(0).detach().cpu().numpy()[:x_len].astype(np.float32)
        if len(freq_np) < x_len:
            pad_n = x_len - len(freq_np)
            freq_np = np.pad(freq_np, (0, pad_n), mode="edge")
            conf_np = np.pad(conf_np, (0, pad_n), mode="edge")
        if len(freq_np) >= 11:
            freq_np = savgol_filter(freq_np, 11, 3).astype(np.float32)
        f0_raw = freq_np.copy()

        x = np.arange(x_len, dtype=np.float64) * (float(hop_length) / float(sr))
        audio_x = np.arange(0, len(audio), dtype=np.float64) / float(sr)
        audio_interp = np.interp(x, audio_x, np.abs(audio))
        audio_smooth = np.convolve(audio_interp, np.array([0.25, 0.25, 0.5]), mode="same")

        f0_v = freq_np.copy()
        f0_v[(conf_np < 0.04) | (audio_smooth < 0.0005)] = 0.0

        if target_frames is None and not exact_pad and len(audio) % hop_length == 0:
            f0_v = np.pad(f0_v, (0, 1))
            f0_raw = np.pad(f0_raw, (0, 1))
            conf_np = np.pad(conf_np, (0, 1))

        return PitchResult(
            f0_voiced=f0_v.astype(np.float32),
            f0_raw=f0_raw.astype(np.float32),
            confidence=conf_np.astype(np.float32),
            extractor="torchcrepe" + ("_viterbi" if viterbi else ""),
            frame_rate_hz=float(sr) / float(hop_length),
        )

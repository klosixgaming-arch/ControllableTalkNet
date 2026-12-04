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
        audio_22k: np.ndarray,
        times_src: np.ndarray,
        f0_src: np.ndarray,
        f0_raw_src: np.ndarray,
        conf_src: np.ndarray,
        hop_length: int = 256,
        sr: int = 22050,
        audio_threshold: float = 0.0005,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate extracted F0 onto TalkNet's exact 22050 Hz / hop 256 mel frame grid."""
        x_dst = np.arange(0, len(audio_22k), hop_length, dtype=np.float64) / float(sr)
        if len(audio_22k) % hop_length == 0:
            x_dst = np.append(x_dst, len(audio_22k) / float(sr))

        # Interpolate raw continuous pitch cleanly, and gate voicedness separately to prevent 0-Hz slope artifacts
        voiced_src = (f0_src > 1e-3).astype(np.float64)
        f0_raw_dst = np.interp(x_dst, times_src, f0_raw_src).astype(np.float32)
        conf_dst = np.interp(x_dst, times_src, conf_src).astype(np.float32)
        voiced_dst = np.interp(x_dst, times_src, voiced_src) >= 0.5

        # Match TalkNet's exact audio amplitude silence gate
        audio_x = np.arange(0, len(audio_22k), dtype=np.float64) / float(sr)
        audio_abs = np.interp(x_dst, audio_x, np.abs(audio_22k))
        audio_smooth = np.convolve(audio_abs, np.array([0.25, 0.25, 0.5]), mode="same")

        f0_dst = np.where(voiced_dst & (audio_smooth >= audio_threshold), f0_raw_dst, 0.0).astype(np.float32)
        return f0_dst, f0_raw_dst, conf_dst

    def extract_talknet_f0(
        self,
        audio_22k: np.ndarray,
        method: str = "rmvpe",
        hop_length: int = 256,
        fmin: float = 50.0,
        fmax: float = 1100.0,
        rmvpe_threshold: float = 0.03,
    ) -> PitchResult:
        """Extract F0 aligned to TalkNet's exact mel frame count for 22050 Hz float32 audio."""
        audio_22k = np.asarray(audio_22k, dtype=np.float32)
        m = (method or "rmvpe").strip().lower()

        if m == "fcpe":
            try:
                return self._extract_fcpe(audio_22k, hop_length, fmin, fmax)
            except ImportError:
                m = "rmvpe"

        if m in ("torchcrepe", "crepe", "legacy"):
            return self._extract_torchcrepe(audio_22k, hop_length, fmin, fmax, viterbi=(m == "legacy"))

        # Default: RMVPE (fast, singing-grade, CUDA/XPU/ROCm/MPS/CPU)
        rmvpe = self.get_rmvpe()
        f0_100hz, f0_raw_100hz, conf_100hz = rmvpe.infer_from_audio(audio_22k, 22050, thred=rmvpe_threshold)
        f0_100hz = np.where((f0_100hz >= fmin) & (f0_100hz <= fmax), f0_100hz, 0.0).astype(np.float32)
        times_100hz = np.arange(len(f0_100hz), dtype=np.float64) * 0.01
        f0_v, f0_r, conf = self._align_to_talknet_grid(
            audio_22k, times_100hz, f0_100hz, f0_raw_100hz, conf_100hz, hop_length=hop_length
        )
        return PitchResult(f0_voiced=f0_v, f0_raw=f0_r, confidence=conf, extractor="rmvpe")

    def _extract_fcpe(
        self, audio_22k: np.ndarray, hop_length: int, fmin: float, fmax: float
    ) -> PitchResult:
        model = self._get_fcpe()
        audio_16k = resample_audio(audio_22k, 22050, 16000)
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
            audio_22k, times, f0_100hz, f0_100hz, conf_100hz, hop_length=hop_length
        )
        return PitchResult(f0_voiced=f0_v, f0_raw=f0_r, confidence=conf, extractor="fcpe")

    def _extract_torchcrepe(
        self,
        audio_22k: np.ndarray,
        hop_length: int,
        fmin: float,
        fmax: float,
        viterbi: bool = False,
    ) -> PitchResult:
        import torchcrepe

        # torchcrepe runs natively on cuda/xpu/mps/cpu via standard PyTorch convs
        audio_t = torch.from_numpy(audio_22k).float().unsqueeze(0)
        decoder = torchcrepe.decode.viterbi if viterbi else torchcrepe.decode.weighted_argmax
        with torch.inference_mode():
            freq, period = torchcrepe.predict(
                audio_t,
                22050,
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

        x_len = len(np.arange(0, len(audio_22k), hop_length))
        freq_np = freq.squeeze(0).detach().cpu().numpy()[:x_len].astype(np.float32)
        conf_np = period.squeeze(0).detach().cpu().numpy()[:x_len].astype(np.float32)
        if len(freq_np) >= 11:
            freq_np = savgol_filter(freq_np, 11, 3).astype(np.float32)
        f0_raw = freq_np.copy()

        x = np.arange(0, len(audio_22k), hop_length, dtype=np.float64) / 22050.0
        audio_x = np.arange(0, len(audio_22k), dtype=np.float64) / 22050.0
        audio_interp = np.interp(x, audio_x, np.abs(audio_22k))
        audio_smooth = np.convolve(audio_interp, np.array([0.25, 0.25, 0.5]), mode="same")

        f0_v = freq_np.copy()
        f0_v[(conf_np < 0.04) | (audio_smooth < 0.0005)] = 0.0

        if len(audio_22k) % hop_length == 0:
            f0_v = np.pad(f0_v, (0, 1))
            f0_raw = np.pad(f0_raw, (0, 1))
            conf_np = np.pad(conf_np, (0, 1))

        return PitchResult(
            f0_voiced=f0_v.astype(np.float32),
            f0_raw=f0_raw.astype(np.float32),
            confidence=conf_np.astype(np.float32),
            extractor="torchcrepe" + ("_viterbi" if viterbi else ""),
        )

"""RVC v2 / v1 voice conversion inference with FAISS retrieval and Direct F0 Lock for singing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from talknet2.audio.autotune import estimate_voiced_octave_factor
from talknet2.audio.io import resample_audio
from talknet2.audio.pitch import PitchExtractor
from talknet2.rvc.hubert import ContentVecExtractor
from talknet2.rvc.models import RVC_V2_CONFIGS, SynthesizerTrnMs768NSFsid


@dataclass
class RVCSettings:
    enabled: bool = False
    model_path: Optional[str] = None
    index_path: Optional[str] = None
    f0_up_key: float = 0.0  # semitones (0 when enhancing same character from TalkNet)
    index_rate: float = 0.45  # lower default (0.35-0.55) prevents nasal artifacts on TalkNet output
    protect: float = 0.33  # protect voiceless consonants and breath sounds
    rms_mix_rate: float = 0.25  # 0.0 = pure input loudness envelope, 1.0 = pure RVC loudness
    f0_lock: bool = True  # Lock RVC NSF pitch directly to TalkNet's target/autotuned F0 contour!
    speaker_id: int = 0
    consonant_clarity: float = 0.0  # 0..1: blend crisp Reference Audio ContentVec on unvoiced/consonant bursts
    ref_blend: float = 0.0  # 0..1: blend Reference Audio ContentVec globally across voiced vowels too


def _compute_consonant_blend_alpha(
    ref_f0_100: np.ndarray,
    target_len_50: int,
    consonant_clarity: float,
    ref_blend: float,
) -> np.ndarray:
    """Per-frame (50 Hz) reference blend weight: high on unvoiced consonants, ref_blend on voiced vowels."""
    t_50 = max(1, int(target_len_50))
    f0 = np.asarray(ref_f0_100, dtype=np.float32).reshape(-1)
    if f0.size == 0:
        voiced_50 = np.zeros(t_50, dtype=np.float32)
    else:
        x_src = np.linspace(0.0, 1.0, len(f0), dtype=np.float64)
        x_dst = np.linspace(0.0, 1.0, t_50, dtype=np.float64)
        voiced_50 = (np.interp(x_dst, x_src, (f0 > 1.0).astype(np.float64)) >= 0.5).astype(np.float32)

    if t_50 >= 3:
        p = np.pad(voiced_50, (1, 1), mode="edge")
        # Erode voiced edges by 1 frame (20ms) so plosive release bursts get consonant rescue cleanly
        eroded = np.minimum(voiced_50, np.minimum(p[:-2], p[2:]))
        ep = np.pad(eroded, (1, 1), mode="edge")
        voiced_smooth = 0.25 * ep[:-2] + 0.50 * ep[1:-1] + 0.25 * ep[2:]
    else:
        voiced_smooth = voiced_50

    w_v = float(np.clip(ref_blend, 0.0, 1.0))
    w_c = max(w_v, float(np.clip(consonant_clarity, 0.0, 1.0)))
    alpha = w_c * (1.0 - voiced_smooth) + w_v * voiced_smooth
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def f0_to_coarse(f0_hz: np.ndarray, f0_min: float = 50.0, f0_max: float = 1100.0) -> np.ndarray:
    """Exact RVC mel-scale pitch quantization into 1..255 (0 = unvoiced)."""
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0_hz, 0.0) / 700.0)
    voiced = f0_mel > 0.0
    f0_mel[voiced] = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    coarse = np.zeros_like(f0_hz, dtype=np.int64)
    coarse[voiced] = np.rint(f0_mel[voiced]).astype(np.int64)
    return coarse


def _parse_rvc_checkpoint(ckpt: dict) -> tuple[list, dict[str, torch.Tensor], int, str]:
    """Parse both exported RVC inference .pth and raw training G_*.pth checkpoints."""
    if "weight" in ckpt and "config" in ckpt:
        cfg = list(ckpt["config"])
        sd = ckpt["weight"]
        sr = int(cfg[-1]) if isinstance(cfg[-1], (int, float)) else _parse_sr(ckpt.get("sr", 40000))
        version = str(ckpt.get("version", "v2"))
        # Auto-detect v1 vs v2 from emb_phone shape
        if "enc_p.emb_phone.weight" in sd:
            in_ch = sd["enc_p.emb_phone.weight"].shape[1]
            version = "v2" if in_ch == 768 else "v1"
        return cfg, sd, sr, version

    sd = ckpt["model"] if "model" in ckpt else ckpt
    in_ch = sd["enc_p.emb_phone.weight"].shape[1] if "enc_p.emb_phone.weight" in sd else 768
    version = "v2" if in_ch == 768 else "v1"
    # Infer SR from dec.ups.0 kernel size or dec.noise_convs.0 kernel size
    sr = 40000
    if "dec.ups.0.weight_v" in sd:
        k0 = sd["dec.ups.0.weight_v"].shape[-1]
        if k0 == 24:
            sr = 48000
        elif "enc_q.pre.weight" in sd and sd["enc_q.pre.weight"].shape[1] == 513:
            sr = 32000
    cfg = list(RVC_V2_CONFIGS[sr])
    if "emb_g.weight" in sd:
        cfg[15] = int(sd["emb_g.weight"].shape[0])
    return cfg, sd, sr, version


def _parse_sr(sr_val) -> int:
    if isinstance(sr_val, int):
        return sr_val
    s = str(sr_val).lower().strip()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1000)
    return int(s)


def _match_rms(source: np.ndarray, sr_src: int, target: np.ndarray, sr_tgt: int, mix_rate: float) -> np.ndarray:
    """Match loudness envelope cleanly between input audio and RVC output."""
    if mix_rate >= 0.999:
        return target
    import librosa

    src = resample_audio(source, sr_src, sr_tgt) if sr_src != sr_tgt else source
    n = len(target)
    if len(src) < n:
        src = np.pad(src, (0, n - len(src)))
    else:
        src = src[:n]

    frame_len = max(512, sr_tgt // 20)
    hop = frame_len // 4
    rms1 = librosa.feature.rms(y=src, frame_length=frame_len, hop_length=hop, center=True)[0]
    rms2 = librosa.feature.rms(y=target, frame_length=frame_len, hop_length=hop, center=True)[0]
    x_rms = np.linspace(0.0, 1.0, len(rms1))
    x_wav = np.linspace(0.0, 1.0, n)
    r1 = np.maximum(np.interp(x_wav, x_rms, rms1), 1e-4)
    r2 = np.maximum(np.interp(x_wav, x_rms, rms2), 1e-4)
    gain = np.power(r1, 1.0 - mix_rate) * np.power(r2, mix_rate - 1.0)
    return np.clip(target * gain, -1.0, 1.0).astype(np.float32)


class RVCVoiceModel:
    """Loaded RVC v2/v1 model + optional FAISS index."""

    def __init__(
        self,
        model_path: str | Path,
        index_path: Optional[str | Path] = None,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.model_path = Path(model_path)
        ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
        cfg, sd, sr, version = _parse_rvc_checkpoint(ckpt)
        self.sr = sr
        self.version = version
        in_channels = 768 if version == "v2" else 256

        self.net_g = SynthesizerTrnMs768NSFsid(*cfg, in_channels=in_channels)
        if hasattr(self.net_g, "enc_q"):
            del self.net_g.enc_q
        self.net_g.load_state_dict(sd, strict=False)
        try:
            self.net_g.remove_weight_norm()
        except Exception:
            pass
        self.net_g.to(self.device).eval()

        # Auto-discover sibling .index file if not explicitly passed
        self.index = None
        self.big_npy: Optional[np.ndarray] = None
        idx_p = Path(index_path) if index_path else self._find_sibling_index(self.model_path)
        if idx_p is not None and idx_p.exists():
            try:
                import faiss

                self.index = faiss.read_index(str(idx_p))
                self.big_npy = self.index.reconstruct_n(0, self.index.ntotal)
            except Exception:
                self.index = None
                self.big_npy = None

    @staticmethod
    def _find_sibling_index(model_path: Path) -> Optional[Path]:
        stem = model_path.stem.lower()
        cands = list(model_path.parent.glob("*.index"))
        if not cands:
            return None
        for c in cands:
            if stem in c.stem.lower():
                return c
        return cands[0]


class RVCEngine:
    """RVC v2 inference engine sharing RMVPE and transformers ContentVec with TalkNet."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        pitch_extractor: Optional[PitchExtractor] = None,
        cache_dir: str | Path = ".cache",
        max_loaded_models: int = 3,
    ):
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir)
        self.pitch_extractor = pitch_extractor or PitchExtractor(device=self.device, cache_dir=self.cache_dir)
        self.contentvec = ContentVecExtractor(device=self.device)
        self._models: dict[str, RVCVoiceModel] = {}
        self._max_models = max_loaded_models

    def load_model(self, model_path: str | Path, index_path: Optional[str | Path] = None) -> RVCVoiceModel:
        key = f"{Path(model_path).resolve()}|{Path(index_path).resolve() if index_path else ''}"
        if key in self._models:
            return self._models[key]
        if len(self._models) >= self._max_models:
            oldest = next(iter(self._models))
            del self._models[oldest]
        vm = RVCVoiceModel(model_path, index_path=index_path, device=self.device)
        self._models[key] = vm
        return vm

    @torch.inference_mode()
    def convert(
        self,
        audio: np.ndarray,
        sr: int,
        settings: RVCSettings,
        locked_f0_hz: Optional[np.ndarray] = None,
        locked_f0_frame_rate: float = 22050.0 / 256.0,
        ref_audio: Optional[np.ndarray] = None,
        ref_sr: int = 22050,
    ) -> tuple[np.ndarray, int]:
        """
        Convert TalkNet (or arbitrary) audio through an RVC model.
        If `settings.f0_lock` is True and `locked_f0_hz` is provided, locks RVC pitch directly to the
        TalkNet/autotuned singing melody for artifact-free pitch accuracy!
        If `ref_audio` is supplied and `consonant_clarity` or `ref_blend` > 0, blends clean Reference Audio
        ContentVec features into RVC (principally on unvoiced consonants) while keeping TalkNet vowels/accent!
        """
        if not settings.model_path:
            raise ValueError("RVC enabled but no RVC model_path specified.")
        vm = self.load_model(settings.model_path, settings.index_path)

        audio_f = np.asarray(audio, dtype=np.float32)
        audio_16k = resample_audio(audio_f, sr, 16000) if sr != 16000 else audio_f

        ref_16k: Optional[np.ndarray] = None
        if ref_audio is not None and (float(settings.consonant_clarity) > 0.0 or float(settings.ref_blend) > 0.0):
            r_f = np.asarray(ref_audio, dtype=np.float32)
            ref_16k = resample_audio(r_f, int(ref_sr), 16000) if int(ref_sr) != 16000 else r_f.copy()
            if len(ref_16k) < len(audio_16k):
                ref_16k = np.pad(ref_16k, (0, len(audio_16k) - len(ref_16k)))
            elif len(ref_16k) > len(audio_16k):
                ref_16k = ref_16k[: len(audio_16k)]

        # Chunk long clips (>18s) cleanly with 0.5s crossfade so iGPUs/8GB cards never OOM
        chunk_sec = 18.0
        if len(audio_16k) > int(chunk_sec * 16000):
            return self._convert_chunked(audio_16k, vm, settings, locked_f0_hz, locked_f0_frame_rate, ref_16k=ref_16k)

        out = self._convert_single(audio_16k, vm, settings, locked_f0_hz, locked_f0_frame_rate, ref_16k=ref_16k)
        out = _match_rms(audio_f, sr, out, vm.sr, settings.rms_mix_rate)
        return out, vm.sr

    def _convert_single(
        self,
        audio_16k: np.ndarray,
        vm: RVCVoiceModel,
        settings: RVCSettings,
        locked_f0_hz: Optional[np.ndarray],
        locked_f0_frame_rate: float,
        ref_16k: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        # 1) ContentVec 50 Hz features (+ optional crisp Reference Consonant Blending) -> upsample 2x to 100 Hz
        feats = self.contentvec.extract_features(audio_16k, 16000, version=vm.version)  # [1, T_50, D]
        rmvpe = self.pitch_extractor.get_rmvpe()

        if ref_16k is not None and (float(settings.consonant_clarity) > 0.0 or float(settings.ref_blend) > 0.0):
            ref_feats = self.contentvec.extract_features(ref_16k, 16000, version=vm.version)
            if ref_feats.shape[1] != feats.shape[1]:
                ref_feats = F.interpolate(
                    ref_feats.permute(0, 2, 1), size=feats.shape[1], mode="linear", align_corners=False
                ).permute(0, 2, 1)
            ref_f0_100, _, _ = rmvpe.infer_from_audio_16k(ref_16k, thred=0.03)
            alpha_np = _compute_consonant_blend_alpha(
                ref_f0_100,
                feats.shape[1],
                consonant_clarity=float(settings.consonant_clarity),
                ref_blend=float(settings.ref_blend),
            )
            alpha_t = torch.from_numpy(alpha_np).to(device=feats.device, dtype=feats.dtype).view(1, -1, 1)
            feats = feats * (1.0 - alpha_t) + ref_feats * alpha_t

        feats_orig = feats.clone()

        # 2) Optional FAISS index retrieval
        if vm.index is not None and vm.big_npy is not None and settings.index_rate > 0.0:
            npy = feats[0].detach().cpu().numpy().astype(np.float32)
            k = min(8, vm.index.ntotal)
            scores, ix = vm.index.search(npy, k=k)
            weights = 1.0 / np.maximum(np.square(scores), 1e-6)
            weights /= weights.sum(axis=1, keepdims=True)
            retrieved = np.sum(vm.big_npy[ix] * weights[:, :, None], axis=1)
            ret_t = torch.from_numpy(retrieved).unsqueeze(0).to(device=self.device, dtype=feats.dtype)
            feats = ret_t * float(settings.index_rate) + feats * (1.0 - float(settings.index_rate))

        # Upsample 50 Hz -> 100 Hz
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2.0).permute(0, 2, 1)
        feats_orig = F.interpolate(feats_orig.permute(0, 2, 1), scale_factor=2.0).permute(0, 2, 1)
        t_len = feats.shape[1]

        # 3) Pitch extraction or Direct F0 Lock!
        extracted_f0, _, _ = rmvpe.infer_from_audio_16k(audio_16k, thred=0.03)

        if settings.f0_lock and locked_f0_hz is not None and len(locked_f0_hz) >= 2:
            # Resample locked target F0 (TalkNet/autotuned melody) onto the exact 100 Hz RVC frame grid
            x_src = np.arange(len(locked_f0_hz), dtype=np.float64) / float(locked_f0_frame_rate)
            x_dst = np.arange(t_len, dtype=np.float64) * 0.01
            voiced_src = (locked_f0_hz > 1e-3).astype(np.float64)
            nz = np.where(locked_f0_hz > 1e-3)[0]
            if len(nz) >= 2:
                f0_fill = np.interp(np.arange(len(locked_f0_hz)), nz, locked_f0_hz[nz])
                f0_100 = np.interp(x_dst, x_src, f0_fill).astype(np.float32)
                v_mask = np.interp(x_dst, x_src, voiced_src) >= 0.5
                f0_100 = np.where(v_mask, f0_100, 0.0).astype(np.float32)
                # Ensure octave aligns with TalkNet output if TalkNet shifted octave naturally
                oct_fac = estimate_voiced_octave_factor(extracted_f0, f0_100)
                f0_100 = f0_100 * float(oct_fac)
            else:
                f0_100 = extracted_f0
        else:
            f0_100 = extracted_f0

        # Align f0 length to t_len
        if len(f0_100) < t_len:
            f0_100 = np.pad(f0_100, (0, t_len - len(f0_100)))
        else:
            f0_100 = f0_100[:t_len]

        # Apply optional semitone pitch shift
        if settings.f0_up_key != 0.0:
            factor = 2.0 ** (float(settings.f0_up_key) / 12.0)
            f0_100 = np.where(f0_100 > 0.0, f0_100 * factor, 0.0).astype(np.float32)

        pitch_coarse = f0_to_coarse(f0_100)

        # 4) Protect voiceless consonants/breath
        if settings.protect < 0.5 and vm.index is not None and settings.index_rate > 0.0:
            pitchff = torch.from_numpy(f0_100).to(self.device).unsqueeze(0).unsqueeze(-1)
            mask = torch.where(pitchff > 1.0, torch.ones_like(pitchff), torch.full_like(pitchff, float(settings.protect)))
            feats = feats * mask + feats_orig * (1.0 - mask)

        # 5) Run RVC NSF-HiFiGAN synthesis
        p_len = torch.tensor([t_len], dtype=torch.long, device=self.device)
        pitch_t = torch.from_numpy(pitch_coarse).unsqueeze(0).to(self.device)
        pitchf_t = torch.from_numpy(f0_100).unsqueeze(0).to(self.device)
        sid_t = torch.tensor([int(settings.speaker_id)], dtype=torch.long, device=self.device)

        audio_out = vm.net_g.infer(feats, p_len, pitch_t, pitchf_t, sid_t)[0, 0]
        return np.clip(audio_out.detach().cpu().numpy().astype(np.float32), -1.0, 1.0)

    def _convert_chunked(
        self,
        audio_16k: np.ndarray,
        vm: RVCVoiceModel,
        settings: RVCSettings,
        locked_f0_hz: Optional[np.ndarray],
        locked_f0_frame_rate: float,
        ref_16k: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, int]:
        chunk_s = 16 * 16000
        overlap_s = int(0.4 * 16000)
        step_s = chunk_s - overlap_s
        scale_sr = vm.sr / 16000.0
        out_chunks: list[np.ndarray] = []

        pos = 0
        n = len(audio_16k)
        while pos < n:
            end = min(pos + chunk_s, n)
            sub_wav = audio_16k[pos:end]
            sub_ref = ref_16k[pos:end] if ref_16k is not None else None
            sub_f0 = None
            if locked_f0_hz is not None:
                f0_start = int(round((pos / 16000.0) * locked_f0_frame_rate))
                f0_end = int(round((end / 16000.0) * locked_f0_frame_rate))
                sub_f0 = locked_f0_hz[f0_start:f0_end]
            out_chunks.append(self._convert_single(sub_wav, vm, settings, sub_f0, locked_f0_frame_rate, ref_16k=sub_ref))
            if end >= n:
                break
            pos += step_s

        # Overlap-add linear crossfade
        ov_out = int(round(overlap_s * scale_sr))
        result = out_chunks[0]
        for nxt in out_chunks[1:]:
            ov = min(ov_out, len(result), len(nxt))
            if ov > 0:
                fade = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                blended = result[-ov:] * (1.0 - fade) + nxt[:ov] * fade
                result = np.concatenate([result[:-ov], blended, nxt[ov:]])
            else:
                result = np.concatenate([result, nxt])

        result = _match_rms(audio_16k, 16000, result, vm.sr, settings.rms_mix_rate)
        return result, vm.sr

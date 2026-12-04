"""Core ControllableTalkNet 2.0 synthesis pipeline (LRU voice cache, F0/duration cache, Autotune, srec, RVC)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch

from talknet2.audio.autotune import (
    AutotuneSettings,
    autotune_f0_contour,
    detect_key_and_scale,
    post_pitch_track_tdpsola,
    synthesize_f0_preview,
)
from talknet2.audio.io import hash_audio_array, load_audio, normalize_loudness, save_audio_bytes
from talknet2.audio.pitch import PitchExtractor, PitchResult
from talknet2.config import ROOT_DIR, AppConfig
from talknet2.device import empty_cache, get_system_info, select_device
from talknet2.engines import SeedVCEngine, SeedVCSettings, VoxCPM2Engine, VoxCPM2Settings
from talknet2.model_manager import ModelManager, VoiceModelInfo
from talknet2.models.aligner import (
    QuartzNetAligner,
    load_aligner,
    rescale_durations,
    stabilize_sustained_diphthongs,
)
from talknet2.models.bigvgan import BigVGAN48kVocoder
from talknet2.models.hifigan import HiFiGANVocoder
from talknet2.models.novasr import NovaSRUpsampler
from talknet2.models.onnx_runtime import OnnxVocoderSession, export_hifigan_to_onnx
from talknet2.models.talknet import TalkNetDurs, TalkNetPitch, TalkNetSinger, TalkNetSpect, load_talknet_nemo
from talknet2.models.vocab import ArpabetTextParser
from talknet2.models.vqgan import SpectrogramReconstructor
from talknet2.rvc.inference import RVCEngine, RVCSettings
from talknet2.whisper_asr import WhisperTranscriber


def _resample_f0_contour(f0: np.ndarray, target_len: int) -> np.ndarray:
    """Resample an F0 contour smoothly across frame rates (e.g. 86.13 fps <-> 100.0 fps) without zeroing glides."""
    arr = np.asarray(f0, dtype=np.float32).reshape(-1)
    if target_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    if len(arr) == target_len:
        return arr.copy()
    if len(arr) == 1:
        return np.full(target_len, float(arr[0]), dtype=np.float32)

    x_src = np.linspace(0.0, 1.0, len(arr), dtype=np.float64)
    x_dst = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    voiced_dst = np.interp(x_dst, x_src, (arr > 1e-3).astype(np.float64)) >= 0.5
    nz = np.where(arr > 1e-3)[0]
    if len(nz) >= 2:
        f0_fill = np.interp(np.arange(len(arr)), nz, arr[nz])
        out = np.interp(x_dst, x_src, f0_fill).astype(np.float32)
        return np.where(voiced_dst, out, 0.0).astype(np.float32)
    if len(nz) == 1:
        return np.where(voiced_dst, float(arr[nz[0]]), 0.0).astype(np.float32)
    return np.zeros(target_len, dtype=np.float32)


@dataclass
class LoadedVoiceBundle:
    info: VoiceModelInfo
    spect: TalkNetSpect
    durs: Optional[TalkNetDurs]
    pitch: Optional[TalkNetPitch]
    vocoder: Optional[HiFiGANVocoder] = None
    onnx_vocoder: Optional[OnnxVocoderSession] = None
    bigvgan_vocoder: Optional[BigVGAN48kVocoder] = None


@dataclass
class SynthesisRequest:
    voice_id: str
    transcript: str = ""
    reference_audio_path: Optional[str] = None
    disable_reference: bool = False  # dra
    direct_rvc: bool = False  # skip TalkNet completely and convert Reference Audio directly via RVC v2
    engine: str = "talknet"  # talknet | direct_rvc | voxcpm2 | seedvc_v1_f0
    pitch_shift_semitones: float = 0.0
    speed: float = 1.0  # applies to dra mode or duration scaling
    pitch_extractor: str = "rmvpe"  # rmvpe | fcpe | torchcrepe | legacy
    custom_f0_hz: Optional[list[float]] = None  # optional F0 edited in the Piano Roll UI
    custom_f0_frame_rate: Optional[float] = None
    autotune: AutotuneSettings = field(default_factory=AutotuneSettings)
    use_srec: bool = False  # GPU/XPU VQGAN metallic-noise reduction (22.05 kHz voices)
    use_superres: bool = True  # super-res when RVC is off and voice is 22.05 kHz
    superres_mode: str = "novasr"  # novasr (48kHz default) | hifisr (32kHz legacy) | off
    fix_ay_diphthongs: bool = True  # stabilize sustained EY/AY diphthongs against "ee" collapse
    denoise_strength: float = 35.0
    normalize_output: bool = True
    rvc: RVCSettings = field(default_factory=RVCSettings)
    voxcpm2: VoxCPM2Settings = field(default_factory=VoxCPM2Settings)
    seedvc: SeedVCSettings = field(default_factory=SeedVCSettings)
    output_format: str = "wav"  # wav | flac | mp3
    output_sample_rate: Optional[int] = None  # optional resample on export


@dataclass
class SynthesisResult:
    id: str
    audio: np.ndarray
    sample_rate: int
    arpa: str
    timings_ms: dict[str, float]
    detected_key: Optional[str]
    detected_scale: Optional[str]
    align_score: Optional[float]
    f0_used_hz: list[float]
    output_path: str
    used_rvc: bool
    native_sample_rate: int = 22050
    frame_rate_hz: float = 22050.0 / 256.0


class ControllableTalkNet2:
    """Thread-safe, fast, cross-vendor ControllableTalkNet 2.0 runtime engine (22.05 kHz + Native 48 kHz)."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig.load()
        self.device = select_device(self.config.device)
        self.models = ModelManager(self.config)
        self.parser = ArpabetTextParser(self.config.horsewords_path)

        # Lazy singletons (near-instant startup!)
        self._aligner: Optional[QuartzNetAligner] = None
        self._pitch_extractor: Optional[PitchExtractor] = None
        self._sr_vocoder: Optional[HiFiGANVocoder] = None
        self._rec_vocoder: Optional[HiFiGANVocoder] = None
        self._bigvgan_48k: Optional[BigVGAN48kVocoder] = None
        self._novasr: Optional[NovaSRUpsampler] = None
        self._srec: Optional[SpectrogramReconstructor] = None
        self._rvc_engine: Optional[RVCEngine] = None
        self._whisper: Optional[WhisperTranscriber] = None
        self._voxcpm2_engine: Optional[VoxCPM2Engine] = None
        self._seedvc_engine: Optional[SeedVCEngine] = None

        # LRU voice bundle cache + feature caches
        self._voice_cache: OrderedDict[str, LoadedVoiceBundle] = OrderedDict()
        self._pitch_cache: OrderedDict[str, PitchResult] = OrderedDict()
        self._dur_cache: OrderedDict[str, tuple[np.ndarray, float]] = OrderedDict()
        self._lock = threading.RLock()

    def system_info(self) -> dict[str, Any]:
        return get_system_info(self.device)

    def get_aligner(self) -> QuartzNetAligner:
        with self._lock:
            if self._aligner is None:
                self._aligner = load_aligner(
                    device=self.device,
                    cache_dir=self.config.cache_dir,
                    extra_dirs=self.config.all_model_dirs(),
                )
            return self._aligner

    def get_pitch_extractor(self) -> PitchExtractor:
        with self._lock:
            if self._pitch_extractor is None:
                self._pitch_extractor = PitchExtractor(
                    device=self.device,
                    cache_dir=self.config.cache_dir,
                    extra_dirs=self.config.all_model_dirs(),
                )
            return self._pitch_extractor

    def get_rvc_engine(self) -> RVCEngine:
        with self._lock:
            if self._rvc_engine is None:
                self._rvc_engine = RVCEngine(
                    device=self.device,
                    pitch_extractor=self.get_pitch_extractor(),
                    cache_dir=self.config.cache_dir,
                )
            return self._rvc_engine

    def get_voxcpm2_engine(self) -> VoxCPM2Engine:
        with self._lock:
            if self._seedvc_engine is not None:
                self._seedvc_engine.unload()
            if self._voxcpm2_engine is None:
                self._voxcpm2_engine = VoxCPM2Engine(device=self.device, cache_dir=self.config.cache_dir)
            return self._voxcpm2_engine

    def get_seedvc_engine(self) -> SeedVCEngine:
        with self._lock:
            if self._voxcpm2_engine is not None:
                self._voxcpm2_engine.unload()
            if self._seedvc_engine is None:
                self._seedvc_engine = SeedVCEngine(device=self.device, cache_dir=self.config.cache_dir)
            return self._seedvc_engine

    def unload_aux_engines(self) -> None:
        """Release isolated VoxCPM2 and Seed-VC worker processes to free GPU VRAM cleanly."""
        with self._lock:
            if self._voxcpm2_engine is not None:
                self._voxcpm2_engine.unload()
            if self._seedvc_engine is not None:
                self._seedvc_engine.unload()
            empty_cache(self.device)

    def get_whisper(self) -> WhisperTranscriber:
        with self._lock:
            if self._whisper is None:
                self._whisper = WhisperTranscriber(device=self.device, model_id=self.config.whisper_model)
            return self._whisper

    def _get_sr_vocoder(self) -> HiFiGANVocoder:
        with self._lock:
            if self._sr_vocoder is None:
                sr_path = self.models.ensure_shared_asset("hifisr")
                self._sr_vocoder = HiFiGANVocoder(sr_path, "config_32k", self.device)
            return self._sr_vocoder

    def _get_bigvgan_48k(self) -> BigVGAN48kVocoder:
        with self._lock:
            if self._bigvgan_48k is None:
                self._bigvgan_48k = BigVGAN48kVocoder(device=self.device, cache_dir=self.config.cache_dir)
            return self._bigvgan_48k

    def _get_novasr(self) -> NovaSRUpsampler:
        with self._lock:
            if self._novasr is None:
                self._novasr = NovaSRUpsampler(device=self.device, cache_dir=self.config.cache_dir)
            return self._novasr

    def _get_srec_stack(self) -> tuple[SpectrogramReconstructor, HiFiGANVocoder]:
        with self._lock:
            if self._srec is None:
                vq_path = self.models.ensure_shared_asset("vqgan32_universal_57000.ckpt")
                cfg_p = ROOT_DIR / "core" / "vqgan_config.yaml"
                self._srec = SpectrogramReconstructor(vq_path, self.device, cfg_p, self.config.cache_dir)
            if self._rec_vocoder is None:
                rec_path = self.models.ensure_shared_asset("hifirec")
                self._rec_vocoder = HiFiGANVocoder(rec_path, "config_v1", self.device)
            return self._srec, self._rec_vocoder

    def load_voice(self, voice_id: str) -> LoadedVoiceBundle:
        """Load voice bundle into LRU cache (ms-level after first .safetensors conversion)."""
        with self._lock:
            if voice_id in self._voice_cache:
                self._voice_cache.move_to_end(voice_id)
                return self._voice_cache[voice_id]

            info = self.models.get_voice(voice_id)
            if info is None:
                # Allow loading remote Google Drive ID if requested
                info = self.models.ensure_remote_voice(voice_id)

            vdir = Path(info.path)
            singer_p = vdir / "TalkNetSinger.nemo"
            spect_p = vdir / "TalkNetSpect.nemo"
            main_p = singer_p if singer_p.exists() else spect_p
            spect = load_talknet_nemo(main_p, self.device, self.config.cache_dir)
            assert isinstance(spect, TalkNetSpect)

            durs_p = vdir / "TalkNetDurs.nemo"
            pitch_p = vdir / "TalkNetPitch.nemo"
            durs_m = load_talknet_nemo(durs_p, self.device, self.config.cache_dir) if durs_p.exists() else None
            pitch_m = load_talknet_nemo(pitch_p, self.device, self.config.cache_dir) if pitch_p.exists() else None
            if isinstance(durs_m, TalkNetDurs) and isinstance(pitch_m, TalkNetPitch):
                spect.attach_predictors(durs_m, pitch_m)

            voc: Optional[HiFiGANVocoder] = None
            onnx_voc: Optional[OnnxVocoderSession] = None
            bigvgan_voc: Optional[BigVGAN48kVocoder] = None

            if spect.is_48k:
                info.sample_rate = spect.sample_rate
                info.vocoder_type = "bigvgan_48k"
                bigvgan_voc = self._get_bigvgan_48k()
            else:
                voc_p = vdir / "hifiganmodel"
                if not voc_p.exists():
                    # Fallback to shared universal HiFi-GAN if voice skipped HiFi-GAN training (e.g. RVC-rendered voice)
                    voc_p = self.models.ensure_shared_asset("hifigan_universal_g")

                conf_p = vdir / "config.json"
                voc = HiFiGANVocoder(voc_p, conf_p if conf_p.exists() else "config_v1", self.device)

                if self.config.use_onnx_inference:
                    try:
                        onnx_p = export_hifigan_to_onnx(voc.generator, voc_p, Path(self.config.cache_dir))
                        onnx_voc = OnnxVocoderSession(onnx_p, device_hint=self.config.device)
                    except Exception:
                        onnx_voc = None

            bundle = LoadedVoiceBundle(
                info=info,
                spect=spect,
                durs=durs_m if isinstance(durs_m, TalkNetDurs) else None,
                pitch=pitch_m if isinstance(pitch_m, TalkNetPitch) else None,
                vocoder=voc,
                onnx_vocoder=onnx_voc,
                bigvgan_vocoder=bigvgan_voc,
            )

            # Evict oldest if LRU full
            while len(self._voice_cache) >= max(1, int(self.config.lru_voice_cache_size)):
                self._voice_cache.popitem(last=False)
                empty_cache(self.device)

            self._voice_cache[voice_id] = bundle
            return bundle

    def analyze_reference(
        self,
        audio_path: str | Path,
        pitch_extractor: str = "rmvpe",
        voice_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Extract cached F0 contour, detected musical key/scale, and waveform metadata for the UI Piano Roll."""
        t0 = time.perf_counter()
        target_sr = 22050
        hop_length = 256
        if voice_id:
            v = self.models.get_voice(voice_id)
            if v is not None and v.sample_rate >= 44100:
                target_sr = 48000
                hop_length = 480

        audio_ref, _ = load_audio(audio_path, target_sr=target_sr, mono=True)
        ahash = hash_audio_array(audio_ref, target_sr)
        cache_key = f"{ahash}|{pitch_extractor}|{target_sr}|{hop_length}"

        if cache_key in self._pitch_cache:
            self._pitch_cache.move_to_end(cache_key)
            pitch_res = self._pitch_cache[cache_key]
        else:
            target_frames = max(1, len(audio_ref) // hop_length) if target_sr >= 44100 else None
            pitch_res = self.get_pitch_extractor().extract_talknet_f0(
                audio_ref,
                method=pitch_extractor,
                hop_length=hop_length,
                sr=target_sr,
                target_frames=target_frames,
            )
            self._pitch_cache[cache_key] = pitch_res
            while len(self._pitch_cache) > 32:
                self._pitch_cache.popitem(last=False)

        det_key, det_scale = detect_key_and_scale(pitch_res.f0_voiced, frame_rate_hz=pitch_res.frame_rate_hz)
        return {
            "audio_hash": ahash,
            "duration_sec": round(len(audio_ref) / float(target_sr), 3),
            "frame_rate_hz": pitch_res.frame_rate_hz,
            "f0_hz": pitch_res.f0_voiced.tolist(),
            "f0_raw_hz": pitch_res.f0_raw.tolist(),
            "confidence": pitch_res.confidence.tolist(),
            "extractor": pitch_res.extractor,
            "detected_key": det_key,
            "detected_scale": det_scale,
            "saved_transcript": self.get_reference_transcript(audio_path),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def _ref_meta_path(self, audio_path: str | Path) -> Path:
        ref_name = Path(audio_path).name
        return Path(self.config.reference_dir) / ".meta" / f"{ref_name}.json"

    def save_reference_transcript(
        self, audio_path: str | Path, transcript: str, raw_text: Optional[str] = None
    ) -> None:
        clean = (transcript or "").strip()
        if not clean or not str(audio_path).strip():
            return
        meta_p = self._ref_meta_path(audio_path)
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "filename": Path(audio_path).name,
            "transcript": clean,
            "raw_text": (raw_text or clean).strip(),
            "updated_at": int(time.time()),
        }
        tmp_p = meta_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_p.replace(meta_p)

    def get_reference_transcript(self, audio_path: str | Path) -> str:
        ref_name = Path(audio_path).name
        if not ref_name:
            return ""
        meta_p = self._ref_meta_path(audio_path)
        if meta_p.exists():
            try:
                data = json.loads(meta_p.read_text(encoding="utf-8"))
                t = str(data.get("transcript", "")).strip()
                if t:
                    return t
            except Exception:
                pass

        # Fallback: recover transcript from most recent output generated with this reference audio
        for folder in (Path(self.config.outputs_dir), Path(self.config.archive_dir)):
            if not folder.exists():
                continue
            try:
                metas = sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]
            except Exception:
                continue
            for mp in metas:
                try:
                    data = json.loads(mp.read_text(encoding="utf-8"))
                    s_ref = str((data.get("settings") or {}).get("reference_audio_path") or "")
                    tr = str(data.get("transcript") or "").strip()
                    if s_ref and Path(s_ref).name == ref_name and tr:
                        self.save_reference_transcript(audio_path, tr)
                        return tr
                except Exception:
                    continue
        return ""

    def transcribe_reference(self, audio_path: str | Path, language: str = "en") -> dict[str, Any]:
        t0 = time.perf_counter()
        audio, sr = load_audio(audio_path, target_sr=16000, mono=True)
        res = self.get_whisper().transcribe(audio, sr, language=language, return_timestamps=False)
        transcript = res.normalized_text or res.raw_text
        self.save_reference_transcript(audio_path, transcript, raw_text=res.raw_text)
        return {
            "raw_text": res.raw_text,
            "transcript": transcript,
            "oov_words": self.parser.find_oov_words(transcript),
            "model_id": res.model_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def debug_pitch_wav(
        self, f0_hz: list[float] | np.ndarray, frame_rate_hz: float = 22050.0 / 256.0
    ) -> bytes:
        sr = 48000 if frame_rate_hz > 95.0 else 22050
        hop = int(round(float(sr) / max(float(frame_rate_hz), 1.0)))
        wav = synthesize_f0_preview(np.asarray(f0_hz, dtype=np.float32), sr=sr, hop_length=hop)
        data, _ = save_audio_bytes(wav, sr, fmt="wav")
        return data

    def invalidate_voice_cache(self, voice_id: Optional[str] = None) -> None:
        """Clear cached voice weights (e.g. after retraining or model meta updates)."""
        with self._lock:
            if voice_id is None:
                self._voice_cache.clear()
            else:
                self._voice_cache.pop(voice_id, None)
            empty_cache(self.device)

    def _get_cached_durations(self, audio_22k: np.ndarray, ahash: str, token_ids: list[int]) -> tuple[np.ndarray, float]:
        tok_key = ",".join(str(x) for x in token_ids)
        key = f"{ahash}|{tok_key}"
        if key in self._dur_cache:
            self._dur_cache.move_to_end(key)
            return self._dur_cache[key]
        durs, score = self.get_aligner().align(audio_22k, token_ids)
        self._dur_cache[key] = (durs, score)
        while len(self._dur_cache) > 64:
            self._dur_cache.popitem(last=False)
        return durs, score

    def _generate_direct_rvc(
        self, req: SynthesisRequest, timings: dict[str, float], t_total: float, save_history: bool
    ) -> SynthesisResult:
        """Convert reference audio directly through RVC v2 without running TalkNet or requiring a transcript."""
        if not req.reference_audio_path:
            raise ValueError("Reference audio is required for Direct RVC mode.")

        rvc_settings = RVCSettings(**asdict(req.rvc))
        rvc_settings.enabled = True
        info = self.models.get_voice(req.voice_id) if (req.voice_id and req.voice_id.strip()) else None
        if not rvc_settings.model_path and info is not None:
            rvc_settings.model_path = info.rvc_model
            rvc_settings.index_path = rvc_settings.index_path or info.rvc_index
        if not rvc_settings.model_path or not Path(rvc_settings.model_path).exists():
            raise ValueError("Direct RVC mode requires a paired RVC model or an explicit RVC .pth model selected.")

        t0 = time.perf_counter()
        audio_48k, _ = load_audio(req.reference_audio_path, target_sr=48000, mono=True)
        timings["load_ref"] = round((time.perf_counter() - t0) * 1000.0, 1)

        detected_key: Optional[str] = None
        detected_scale: Optional[str] = None
        f0_target_np = np.zeros(0, dtype=np.float32)
        locked_f0: Optional[np.ndarray] = None

        has_custom_f0 = req.custom_f0_hz is not None and len(req.custom_f0_hz) > 0
        if has_custom_f0 or req.autotune.enabled:
            target_frames = max(1, len(audio_48k) // 480)
            t0 = time.perf_counter()
            if has_custom_f0:
                f0_np = _resample_f0_contour(np.asarray(req.custom_f0_hz, dtype=np.float32), target_frames)
            else:
                f0_np = (
                    self.get_pitch_extractor()
                    .extract_talknet_f0(
                        audio_48k,
                        method=req.pitch_extractor,
                        hop_length=480,
                        sr=48000,
                        target_frames=target_frames,
                    )
                    .f0_voiced.copy()
                )
            timings["pitch"] = round((time.perf_counter() - t0) * 1000.0, 1)
            if req.pitch_shift_semitones != 0.0:
                factor = 2.0 ** (float(req.pitch_shift_semitones) / 12.0)
                f0_np = np.where(f0_np > 0.0, f0_np * factor, 0.0).astype(np.float32)
            if req.autotune.enabled:
                f0_np, at_meta = autotune_f0_contour(f0_np, req.autotune, frame_rate_hz=100.0)
                detected_key, detected_scale = at_meta["key"], at_meta["scale"]
            else:
                detected_key, detected_scale = detect_key_and_scale(f0_np, frame_rate_hz=100.0)
            f0_target_np = f0_np
            locked_f0 = f0_np
            rvc_settings.f0_lock = True
        elif req.pitch_shift_semitones != 0.0:
            rvc_settings.f0_up_key = float(rvc_settings.f0_up_key) + float(req.pitch_shift_semitones)

        t0 = time.perf_counter()
        audio, out_sr = self.get_rvc_engine().convert(
            audio_48k,
            48000,
            rvc_settings,
            locked_f0_hz=locked_f0,
            locked_f0_frame_rate=100.0,
        )
        timings["rvc"] = round((time.perf_counter() - t0) * 1000.0, 1)

        if req.normalize_output:
            audio = normalize_loudness(audio, target_peak_db=-1.0)
        timings["total"] = round((time.perf_counter() - t_total) * 1000.0, 1)

        base_name = info.name if info is not None else Path(rvc_settings.model_path).stem
        out_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
        out_path_str = ""
        arpa = "(Direct RVC - TalkNet skipped)"
        transcript_label = (req.transcript or "").strip() or f"Direct RVC <- {Path(req.reference_audio_path).name}"
        if save_history:
            out_dir = Path(self.config.outputs_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ext = req.output_format.lower().lstrip(".")
            out_bytes, _ = save_audio_bytes(audio, out_sr, fmt=ext, target_sr=req.output_sample_rate)
            out_file = out_dir / f"{out_id}.{ext}"
            out_file.write_bytes(out_bytes)
            out_path_str = str(out_file)
            meta = {
                "id": out_id,
                "timestamp": int(time.time()),
                "voice_id": req.voice_id or base_name,
                "voice_name": f"{base_name} (Direct RVC)",
                "transcript": transcript_label,
                "arpa": arpa,
                "filename": out_file.name,
                "sample_rate": req.output_sample_rate or out_sr,
                "native_sample_rate": out_sr,
                "duration_sec": round(len(audio) / float(out_sr), 2),
                "timings_ms": timings,
                "used_rvc": True,
                "settings": {
                    "voice_id": req.voice_id,
                    "transcript": req.transcript,
                    "reference_audio_path": req.reference_audio_path,
                    "disable_reference": False,
                    "direct_rvc": True,
                    "pitch_shift_semitones": req.pitch_shift_semitones,
                    "speed": req.speed,
                    "pitch_extractor": req.pitch_extractor,
                    "autotune": asdict(req.autotune),
                    "use_srec": req.use_srec,
                    "use_superres": req.use_superres,
                    "superres_mode": req.superres_mode,
                    "fix_ay_diphthongs": req.fix_ay_diphthongs,
                    "rvc": asdict(rvc_settings),
                },
            }
            (out_dir / f"{out_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if save_history and req.reference_audio_path and (req.transcript or "").strip():
            self.save_reference_transcript(req.reference_audio_path, req.transcript)

        return SynthesisResult(
            id=out_id,
            audio=audio,
            sample_rate=out_sr,
            arpa=arpa,
            timings_ms=timings,
            detected_key=detected_key,
            detected_scale=detected_scale,
            align_score=None,
            f0_used_hz=f0_target_np.tolist(),
            output_path=out_path_str,
            used_rvc=True,
            native_sample_rate=out_sr,
            frame_rate_hz=100.0,
        )

    def _maybe_apply_rvc_postpass(
        self,
        audio: np.ndarray,
        sr: int,
        req: SynthesisRequest,
        info: Optional[VoiceModelInfo],
        timings: dict[str, float],
    ) -> tuple[np.ndarray, int, bool, RVCSettings]:
        rvc_settings = RVCSettings(**asdict(req.rvc))
        if not rvc_settings.enabled:
            return audio, sr, False, rvc_settings
        if not rvc_settings.model_path and info is not None and info.rvc_model:
            rvc_settings.model_path = info.rvc_model
            if not rvc_settings.index_path and info.rvc_index:
                rvc_settings.index_path = info.rvc_index
        if not rvc_settings.model_path:
            return audio, sr, False, rvc_settings
        # On high-clarity VoxCPM2 / Seed-VC outputs, do not smear with external ref blending
        rvc_settings.consonant_clarity = 0.0
        rvc_settings.ref_blend = 0.0
        t0 = time.perf_counter()
        out_audio, out_sr = self.get_rvc_engine().convert(audio, sr, rvc_settings)
        timings["rvc"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return out_audio, out_sr, True, rvc_settings

    def _generate_voxcpm2(
        self,
        req: SynthesisRequest,
        timings: dict[str, float],
        t_total: float,
        save_history: bool,
    ) -> SynthesisResult:
        if not req.transcript or not req.transcript.strip():
            raise ValueError("Transcript cannot be empty for VoxCPM2.")
        info = self.models.get_voice(req.voice_id) if req.voice_id else None
        lora_dir = Path(info.voxcpm2_lora_dir) if (info and info.voxcpm2_lora_dir) else None

        def_wav: Optional[Path] = None
        def_txt: Optional[str] = None
        sing_wav: Optional[Path] = None
        sing_txt: Optional[str] = None
        if lora_dir and lora_dir.is_dir():
            p = lora_dir / "default_prompt.wav"
            pt = lora_dir / "default_prompt.txt"
            if p.exists():
                def_wav = p
            if pt.exists():
                def_txt = pt.read_text(encoding="utf-8").strip()
            sp = lora_dir / "singing_prompt.wav"
            spt = lora_dir / "singing_prompt.txt"
            if sp.exists():
                sing_wav = sp
            if spt.exists():
                sing_txt = spt.read_text(encoding="utf-8").strip()

        t0 = time.perf_counter()
        audio, native_sr = self.get_voxcpm2_engine().synthesize(
            text=req.transcript,
            settings=req.voxcpm2,
            lora_dir=lora_dir,
            default_prompt_wav=def_wav,
            default_prompt_text=def_txt,
            singing_prompt_wav=sing_wav,
            singing_prompt_text=sing_txt,
            reference_audio_path=req.reference_audio_path,
        )
        timings["voxcpm2"] = round((time.perf_counter() - t0) * 1000.0, 1)

        audio, out_sr, used_rvc, rvc_settings = self._maybe_apply_rvc_postpass(
            audio, native_sr, req, info, timings
        )
        if req.normalize_output:
            audio = normalize_loudness(audio, target_peak_db=-1.0)
        timings["total"] = round((time.perf_counter() - t_total) * 1000.0, 1)

        base_name = info.name if info else (req.voice_id or "VoxCPM2")
        tag_mode = req.voxcpm2.mode or "prompt_lora"
        arpa = f"(VoxCPM2 48 kHz | mode={tag_mode}{' | +RVC' if used_rvc else ''})"
        out_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
        out_path_str = ""
        if save_history:
            out_dir = Path(self.config.outputs_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ext = req.output_format.lower().lstrip(".")
            out_bytes, _ = save_audio_bytes(audio, out_sr, fmt=ext, target_sr=req.output_sample_rate)
            out_file = out_dir / f"{out_id}.{ext}"
            out_file.write_bytes(out_bytes)
            out_path_str = str(out_file)
            meta = {
                "id": out_id,
                "timestamp": int(time.time()),
                "voice_id": req.voice_id or base_name,
                "voice_name": f"{base_name} (VoxCPM2{' + RVC' if used_rvc else ''})",
                "transcript": req.transcript.strip(),
                "arpa": arpa,
                "filename": out_file.name,
                "sample_rate": req.output_sample_rate or out_sr,
                "native_sample_rate": native_sr,
                "duration_sec": round(len(audio) / float(out_sr), 2),
                "timings_ms": timings,
                "used_rvc": used_rvc,
                "settings": {
                    "engine": "voxcpm2",
                    "voice_id": req.voice_id,
                    "transcript": req.transcript,
                    "reference_audio_path": req.reference_audio_path,
                    "voxcpm2": asdict(req.voxcpm2),
                    "rvc": asdict(rvc_settings),
                },
            }
            (out_dir / f"{out_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return SynthesisResult(
            id=out_id,
            audio=audio,
            sample_rate=out_sr,
            arpa=arpa,
            timings_ms=timings,
            detected_key=None,
            detected_scale=None,
            align_score=None,
            f0_used_hz=[],
            output_path=out_path_str,
            used_rvc=used_rvc,
            native_sample_rate=native_sr,
            frame_rate_hz=100.0,
        )

    def _generate_seedvc_v1_f0(
        self,
        req: SynthesisRequest,
        timings: dict[str, float],
        t_total: float,
        save_history: bool,
    ) -> SynthesisResult:
        if not req.reference_audio_path or not Path(req.reference_audio_path).exists():
            raise ValueError("Seed-VC V1 44 kHz F0 requires selecting or uploading Reference Audio first.")
        info = self.models.get_voice(req.voice_id) if req.voice_id else None
        seed_dir = Path(info.seedvc_v1_f0_dir) if (info and info.seedvc_v1_f0_dir) else None
        ckpt_p = (seed_dir / "ft_model.pth") if (seed_dir and (seed_dir / "ft_model.pth").exists()) else None
        cfg_p = (seed_dir / "config.yml") if (seed_dir and (seed_dir / "config.yml").exists()) else None

        target_wav: Optional[Path] = None
        if req.seedvc.target_prompt_path and Path(req.seedvc.target_prompt_path).exists():
            target_wav = Path(req.seedvc.target_prompt_path)
        elif seed_dir and (seed_dir / "target_prompt.wav").exists():
            target_wav = seed_dir / "target_prompt.wav"
        elif info and info.voxcpm2_lora_dir and (Path(info.voxcpm2_lora_dir) / "default_prompt.wav").exists():
            target_wav = Path(info.voxcpm2_lora_dir) / "default_prompt.wav"
        if target_wav is None:
            raise ValueError(
                "No target voice prompt found for Seed-VC V1 F0. Train Seed-VC V1 F0 on this voice first."
            )

        svc = SeedVCSettings(**asdict(req.seedvc))
        if req.pitch_shift_semitones != 0.0 and svc.semi_tone_shift == 0:
            svc.semi_tone_shift = int(round(float(req.pitch_shift_semitones)))

        t0 = time.perf_counter()
        audio, native_sr = self.get_seedvc_engine().convert(
            source_wav=req.reference_audio_path,
            target_wav=target_wav,
            settings=svc,
            ckpt_path=ckpt_p,
            cfg_path=cfg_p,
        )
        timings["seedvc_v1_f0"] = round((time.perf_counter() - t0) * 1000.0, 1)

        audio, out_sr, used_rvc, rvc_settings = self._maybe_apply_rvc_postpass(
            audio, native_sr, req, info, timings
        )
        if req.normalize_output:
            audio = normalize_loudness(audio, target_peak_db=-1.0)
        timings["total"] = round((time.perf_counter() - t_total) * 1000.0, 1)

        base_name = info.name if info else (req.voice_id or "Seed-VC V1 F0")
        ft_label = "FT" if ckpt_p else "Zero-Shot"
        arpa = f"(Seed-VC V1 44 kHz F0 {ft_label} | steps={svc.diffusion_steps} | autoF0={svc.auto_f0_adjust}{' | +RVC' if used_rvc else ''})"
        transcript_label = (req.transcript or "").strip() or f"Seed-VC V1 F0 <- {Path(req.reference_audio_path).name}"
        out_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
        out_path_str = ""
        if save_history:
            out_dir = Path(self.config.outputs_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ext = req.output_format.lower().lstrip(".")
            out_bytes, _ = save_audio_bytes(audio, out_sr, fmt=ext, target_sr=req.output_sample_rate)
            out_file = out_dir / f"{out_id}.{ext}"
            out_file.write_bytes(out_bytes)
            out_path_str = str(out_file)
            meta = {
                "id": out_id,
                "timestamp": int(time.time()),
                "voice_id": req.voice_id or base_name,
                "voice_name": f"{base_name} (Seed-VC F0{' + RVC' if used_rvc else ''})",
                "transcript": transcript_label,
                "arpa": arpa,
                "filename": out_file.name,
                "sample_rate": req.output_sample_rate or out_sr,
                "native_sample_rate": native_sr,
                "duration_sec": round(len(audio) / float(out_sr), 2),
                "timings_ms": timings,
                "used_rvc": used_rvc,
                "settings": {
                    "engine": "seedvc_v1_f0",
                    "voice_id": req.voice_id,
                    "transcript": req.transcript,
                    "reference_audio_path": req.reference_audio_path,
                    "pitch_shift_semitones": req.pitch_shift_semitones,
                    "seedvc": asdict(svc),
                    "rvc": asdict(rvc_settings),
                },
            }
            (out_dir / f"{out_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if save_history and req.reference_audio_path and (req.transcript or "").strip():
            self.save_reference_transcript(req.reference_audio_path, req.transcript)

        return SynthesisResult(
            id=out_id,
            audio=audio,
            sample_rate=out_sr,
            arpa=arpa,
            timings_ms=timings,
            detected_key=None,
            detected_scale=None,
            align_score=None,
            f0_used_hz=[],
            output_path=out_path_str,
            used_rvc=used_rvc,
            native_sample_rate=native_sr,
            frame_rate_hz=100.0,
        )

    def generate(self, req: SynthesisRequest, save_history: bool = True) -> SynthesisResult:
        """Run full ControllableTalkNet 2.0 synthesis pipeline with detailed stage timings."""
        timings: dict[str, float] = {}
        t_total = time.perf_counter()

        eng_mode = (req.engine or "talknet").strip().lower()
        if req.direct_rvc or eng_mode == "direct_rvc":
            return self._generate_direct_rvc(req, timings, t_total, save_history)
        if eng_mode == "voxcpm2":
            return self._generate_voxcpm2(req, timings, t_total, save_history)
        if eng_mode == "seedvc_v1_f0":
            return self._generate_seedvc_v1_f0(req, timings, t_total, save_history)

        if not req.transcript or not req.transcript.strip():
            raise ValueError("Transcript cannot be empty.")

        # 1) Load voice (cached in ms)
        t0 = time.perf_counter()
        bundle = self.load_voice(req.voice_id)
        timings["load_voice"] = round((time.perf_counter() - t0) * 1000.0, 1)

        is_48k = bundle.spect.is_48k
        voice_sr = bundle.spect.sample_rate
        voice_hop = bundle.spect.hop_length
        voice_fps = bundle.spect.frame_rate_hz

        # 2) Tokenize transcript
        t0 = time.perf_counter()
        token_ids, arpa = self.parser.encode(req.transcript)
        if not token_ids:
            raise ValueError("Transcript produced zero valid phonemes.")
        tokens_t = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        timings["tokenize"] = round((time.perf_counter() - t0) * 1000.0, 1)

        detected_key: Optional[str] = None
        detected_scale: Optional[str] = None
        align_score: Optional[float] = None
        f0_target_np: np.ndarray

        # 3) Generate spectrogram (DRA vs Reference Audio Transfer)
        ref_audio_for_rvc: Optional[np.ndarray] = None
        with torch.inference_mode():
            if req.disable_reference:
                t0 = time.perf_counter()
                mel, durs_pred, f0_pred = bundle.spect.generate_spectrogram(
                    tokens=tokens_t,
                    speed=req.speed,
                    pitch_shift_semitones=req.pitch_shift_semitones,
                )
                if req.fix_ay_diphthongs and bundle.durs is not None and bundle.pitch is not None:
                    durs_dra = durs_pred[0].detach().cpu().numpy().astype(np.int64)
                    stab_toks, stab_durs = stabilize_sustained_diphthongs(
                        token_ids, durs_dra, bundle.spect.vocab.labels, frame_rate_hz=voice_fps
                    )
                    if len(stab_toks) != len(token_ids):
                        stab_toks_t = torch.tensor(stab_toks, dtype=torch.long, device=self.device).unsqueeze(0)
                        stab_durs_t = torch.from_numpy(stab_durs).long().view(1, -1).to(self.device)
                        mel = bundle.spect.force_spectrogram(tokens=stab_toks_t, durs=stab_durs_t, f0=f0_pred)
                f0_target_np = f0_pred[0].detach().cpu().numpy().astype(np.float32)
                timings["talknet"] = round((time.perf_counter() - t0) * 1000.0, 1)
            else:
                if not req.reference_audio_path:
                    raise ValueError("Reference audio is required unless disable_reference (DRA) is enabled.")

                t0 = time.perf_counter()
                audio_22k, _ = load_audio(req.reference_audio_path, target_sr=22050, mono=True)
                ref_audio_for_rvc = audio_22k
                ahash_22k = hash_audio_array(audio_22k, 22050)
                durs_22k, align_score = self._get_cached_durations(audio_22k, ahash_22k, token_ids)

                if is_48k:
                    audio_48k, _ = load_audio(req.reference_audio_path, target_sr=48000, mono=True)
                    target_frames = max(1, len(audio_48k) // voice_hop)
                    durs_np = rescale_durations(durs_22k, target_frames)
                else:
                    audio_48k = None
                    durs_np = durs_22k
                    target_frames = int(durs_np.sum())
                timings["align"] = round((time.perf_counter() - t0) * 1000.0, 1)

                t0 = time.perf_counter()
                if req.custom_f0_hz is not None and len(req.custom_f0_hz) > 0:
                    f0_np = np.asarray(req.custom_f0_hz, dtype=np.float32)
                    if is_48k or (
                        req.custom_f0_frame_rate is not None
                        and abs(float(req.custom_f0_frame_rate) - voice_fps) > 1.0
                    ) or abs(len(f0_np) - target_frames) > 4:
                        f0_np = _resample_f0_contour(f0_np, target_frames)
                else:
                    if is_48k:
                        assert audio_48k is not None
                        ahash_pitch = hash_audio_array(audio_48k, 48000)
                        cache_key = f"{ahash_pitch}|{req.pitch_extractor}|48000|{voice_hop}"
                        if cache_key in self._pitch_cache:
                            pitch_res = self._pitch_cache[cache_key]
                        else:
                            pitch_res = self.get_pitch_extractor().extract_talknet_f0(
                                audio_48k,
                                method=req.pitch_extractor,
                                hop_length=voice_hop,
                                sr=48000,
                                target_frames=target_frames,
                            )
                            self._pitch_cache[cache_key] = pitch_res
                    else:
                        cache_key = f"{ahash_22k}|{req.pitch_extractor}|22050|256"
                        if cache_key in self._pitch_cache:
                            pitch_res = self._pitch_cache[cache_key]
                        else:
                            pitch_res = self.get_pitch_extractor().extract_talknet_f0(
                                audio_22k, method=req.pitch_extractor
                            )
                            self._pitch_cache[cache_key] = pitch_res
                    f0_np = pitch_res.f0_voiced.copy()
                timings["pitch"] = round((time.perf_counter() - t0) * 1000.0, 1)

                # Apply semitone shift BEFORE autotune so scale snapping targets the shifted vocal key
                if req.pitch_shift_semitones != 0.0:
                    factor = 2.0 ** (float(req.pitch_shift_semitones) / 12.0)
                    f0_np = np.where(f0_np > 0.0, f0_np * factor, 0.0).astype(np.float32)

                # Pre-synthesis singing autotune (zero vocoder artifacts!)
                t0 = time.perf_counter()
                if req.autotune.enabled and req.autotune.mode in ("pre", "both"):
                    f0_np, at_meta = autotune_f0_contour(f0_np, req.autotune, frame_rate_hz=voice_fps)
                    detected_key, detected_scale = at_meta["key"], at_meta["scale"]
                else:
                    detected_key, detected_scale = detect_key_and_scale(f0_np, frame_rate_hz=voice_fps)
                timings["autotune_pre"] = round((time.perf_counter() - t0) * 1000.0, 1)
                f0_target_np = f0_np

                t0 = time.perf_counter()
                toks_for_spect = tokens_t
                if req.fix_ay_diphthongs:
                    stab_toks, durs_np = stabilize_sustained_diphthongs(
                        token_ids, durs_np, bundle.spect.vocab.labels, frame_rate_hz=voice_fps
                    )
                    if len(stab_toks) != len(token_ids):
                        toks_for_spect = torch.tensor(stab_toks, dtype=torch.long, device=self.device).unsqueeze(0)
                durs_t = torch.from_numpy(durs_np).long().view(1, -1).to(self.device)
                f0_t = torch.from_numpy(f0_np).float().view(1, -1).to(self.device)
                mel = bundle.spect.force_spectrogram(tokens=toks_for_spect, durs=durs_t, f0=f0_t)
                timings["talknet"] = round((time.perf_counter() - t0) * 1000.0, 1)

            # 4) Vocoding (Native 48 kHz BigVGAN OR 22.05 kHz HiFi-GAN / ONNX / srec)
            t0 = time.perf_counter()
            if is_48k:
                assert bundle.bigvgan_vocoder is not None
                audio, out_sr = bundle.bigvgan_vocoder.vocode(mel)
                timings["vocode_48k"] = round((time.perf_counter() - t0) * 1000.0, 1)
            elif req.use_srec:
                srec, rec_voc = self._get_srec_stack()
                mel = srec.reconstruct(mel)
                audio, _ = rec_voc.vocode(mel, denoise_strength=req.denoise_strength)
                out_sr = 22050
                timings["srec_vocode"] = round((time.perf_counter() - t0) * 1000.0, 1)
            elif bundle.onnx_vocoder is not None and bundle.vocoder is not None:
                y_raw = bundle.onnx_vocoder.run(mel.detach().cpu().numpy()).reshape(-1)
                audio = np.clip(y_raw, -1.0, 1.0).astype(np.float32)
                out_sr = 22050
                timings["vocode_onnx"] = round((time.perf_counter() - t0) * 1000.0, 1)
            else:
                assert bundle.vocoder is not None
                audio, _ = bundle.vocoder.vocode(mel, denoise_strength=req.denoise_strength)
                out_sr = 22050
                timings["vocode"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # 5) Determine RVC model path (explicit request OR voice's paired RVC model)
        rvc_settings = RVCSettings(**asdict(req.rvc))
        if rvc_settings.enabled and not rvc_settings.model_path:
            rvc_settings.model_path = bundle.info.rvc_model
            rvc_settings.index_path = rvc_settings.index_path or bundle.info.rvc_index

        use_rvc = bool(rvc_settings.enabled and rvc_settings.model_path and Path(rvc_settings.model_path).exists())

        # 6) Optional post-synthesis pitch tracking (skip if RVC Direct F0 Lock handles it cleanly!)
        if (
            req.autotune.enabled
            and req.autotune.mode in ("post", "both")
            and not (use_rvc and rvc_settings.f0_lock)
            and not req.disable_reference
        ):
            t0 = time.perf_counter()
            out_pitch = (
                self.get_pitch_extractor()
                .extract_talknet_f0(
                    audio,
                    method="rmvpe",
                    hop_length=voice_hop,
                    sr=out_sr,
                    target_frames=len(f0_target_np),
                )
                .f0_voiced
            )
            audio = post_pitch_track_tdpsola(
                audio,
                sr=out_sr,
                source_f0=out_pitch,
                target_f0=f0_target_np,
                hop_length=voice_hop,
                strength=req.autotune.post_strength,
            )
            timings["autotune_post"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # 7) RVC v2 Enhancement (40/48kHz neural timbre + Direct F0 Lock) OR Super-Resolution (22k -> 48k NovaSR / 32k HiFi-SR)
        sr_mode = (req.superres_mode or "novasr").strip().lower()
        if use_rvc:
            t0 = time.perf_counter()
            audio, out_sr = self.get_rvc_engine().convert(
                audio,
                out_sr,
                rvc_settings,
                locked_f0_hz=f0_target_np if (rvc_settings.f0_lock and not req.disable_reference) else None,
                locked_f0_frame_rate=voice_fps,
                ref_audio=ref_audio_for_rvc,
                ref_sr=22050,
            )
            timings["rvc"] = round((time.perf_counter() - t0) * 1000.0, 1)
        elif not is_48k and req.use_superres and sr_mode != "off":
            t0 = time.perf_counter()
            if sr_mode == "novasr":
                audio, out_sr = self._get_novasr().superres(audio, out_sr)
                timings["superres_novasr"] = round((time.perf_counter() - t0) * 1000.0, 1)
            else:
                sr_voc = self._get_sr_vocoder()
                audio, out_sr = sr_voc.superres(audio, out_sr, denoise_strength=req.denoise_strength)
                timings["superres"] = round((time.perf_counter() - t0) * 1000.0, 1)

        if req.normalize_output:
            audio = normalize_loudness(audio, target_peak_db=-1.0)

        timings["total"] = round((time.perf_counter() - t_total) * 1000.0, 1)

        # 8) Save to output history
        out_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
        out_path_str = ""
        if save_history:
            out_dir = Path(self.config.outputs_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ext = req.output_format.lower().lstrip(".")
            out_bytes, _ = save_audio_bytes(audio, out_sr, fmt=ext, target_sr=req.output_sample_rate)
            out_file = out_dir / f"{out_id}.{ext}"
            out_file.write_bytes(out_bytes)
            out_path_str = str(out_file)

            meta = {
                "id": out_id,
                "timestamp": int(time.time()),
                "voice_id": req.voice_id,
                "voice_name": bundle.info.name,
                "transcript": req.transcript,
                "arpa": arpa,
                "filename": out_file.name,
                "sample_rate": req.output_sample_rate or out_sr,
                "native_sample_rate": voice_sr,
                "duration_sec": round(len(audio) / float(out_sr), 2),
                "timings_ms": timings,
                "used_rvc": use_rvc,
                "settings": {
                    "voice_id": req.voice_id,
                    "transcript": req.transcript,
                    "reference_audio_path": req.reference_audio_path,
                    "disable_reference": req.disable_reference,
                    "pitch_shift_semitones": req.pitch_shift_semitones,
                    "speed": req.speed,
                    "pitch_extractor": req.pitch_extractor,
                    "autotune": asdict(req.autotune),
                    "use_srec": req.use_srec,
                    "use_superres": req.use_superres,
                    "superres_mode": sr_mode,
                    "fix_ay_diphthongs": req.fix_ay_diphthongs,
                    "rvc": asdict(rvc_settings),
                },
            }
            (out_dir / f"{out_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if save_history and not req.disable_reference and req.reference_audio_path and req.transcript.strip():
            self.save_reference_transcript(req.reference_audio_path, req.transcript)

        return SynthesisResult(
            id=out_id,
            audio=audio,
            sample_rate=out_sr,
            arpa=arpa,
            timings_ms=timings,
            detected_key=detected_key,
            detected_scale=detected_scale,
            align_score=align_score,
            f0_used_hz=f0_target_np.tolist(),
            output_path=out_path_str,
            used_rvc=use_rvc,
            native_sample_rate=voice_sr,
            frame_rate_hz=voice_fps,
        )

    def list_history(self, limit: int = 100, archived: bool = False) -> list[dict[str, Any]]:
        target_dir = Path(self.config.archive_dir if archived else self.config.outputs_dir)
        if not target_dir.exists():
            return []
        metas = sorted(target_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        items: list[dict[str, Any]] = []
        for mp in metas[:limit]:
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                if not data.get("timestamp"):
                    data["timestamp"] = int(mp.stat().st_mtime)
                audio_p = target_dir / str(data.get("filename", ""))
                data["archived"] = archived
                data["size_kb"] = round(audio_p.stat().st_size / 1024.0, 1) if audio_p.exists() else None
                data["audio_url"] = f"/api/outputs/archived/{data['filename']}" if archived else f"/api/outputs/{data.get('filename', '')}"
                items.append(data)
            except Exception:
                continue
        return items

    def archive_history_item(self, item_id: str, restore: bool = False) -> dict[str, Any]:
        import shutil

        clean_id = Path(item_id).stem
        src_dir = Path(self.config.archive_dir if restore else self.config.outputs_dir)
        dst_dir = Path(self.config.outputs_dir if restore else self.config.archive_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        meta_p = src_dir / f"{clean_id}.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"History item not found: {clean_id}")
        data = json.loads(meta_p.read_text(encoding="utf-8"))
        fname = Path(str(data.get("filename", ""))).name
        audio_p = src_dir / fname if fname else None
        if audio_p is not None and audio_p.exists():
            shutil.move(str(audio_p), str(dst_dir / fname))
        shutil.move(str(meta_p), str(dst_dir / f"{clean_id}.json"))
        data["archived"] = not restore
        return data

    def delete_history_item(self, item_id: str, archived: bool = False) -> bool:
        clean_id = Path(item_id).stem
        target_dir = Path(self.config.archive_dir if archived else self.config.outputs_dir)
        meta_p = target_dir / f"{clean_id}.json"
        if not meta_p.exists():
            return False
        try:
            data = json.loads(meta_p.read_text(encoding="utf-8"))
            fname = Path(str(data.get("filename", ""))).name
            if fname:
                (target_dir / fname).unlink(missing_ok=True)
        except Exception:
            pass
        meta_p.unlink(missing_ok=True)
        return True

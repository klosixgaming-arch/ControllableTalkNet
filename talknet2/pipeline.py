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
from talknet2.model_manager import ModelManager, VoiceModelInfo
from talknet2.models.aligner import QuartzNetAligner, load_aligner
from talknet2.models.hifigan import HiFiGANVocoder
from talknet2.models.onnx_runtime import OnnxVocoderSession, export_hifigan_to_onnx
from talknet2.models.talknet import TalkNetDurs, TalkNetPitch, TalkNetSinger, TalkNetSpect, load_talknet_nemo
from talknet2.models.vocab import ArpabetTextParser
from talknet2.models.vqgan import SpectrogramReconstructor
from talknet2.rvc.inference import RVCEngine, RVCSettings
from talknet2.whisper_asr import WhisperTranscriber


@dataclass
class LoadedVoiceBundle:
    info: VoiceModelInfo
    spect: TalkNetSpect
    durs: Optional[TalkNetDurs]
    pitch: Optional[TalkNetPitch]
    vocoder: Optional[HiFiGANVocoder]
    onnx_vocoder: Optional[OnnxVocoderSession] = None


@dataclass
class SynthesisRequest:
    voice_id: str
    transcript: str
    reference_audio_path: Optional[str] = None
    disable_reference: bool = False  # dra
    pitch_shift_semitones: float = 0.0
    speed: float = 1.0  # applies to dra mode or duration scaling
    pitch_extractor: str = "rmvpe"  # rmvpe | fcpe | torchcrepe | legacy
    custom_f0_hz: Optional[list[float]] = None  # optional F0 edited in the Piano Roll UI
    autotune: AutotuneSettings = field(default_factory=AutotuneSettings)
    use_srec: bool = False  # GPU/XPU VQGAN metallic-noise reduction
    use_superres: bool = True  # 32kHz HiFi-GAN super-res (auto-skipped if RVC is enabled unless forced)
    denoise_strength: float = 35.0
    normalize_output: bool = True
    rvc: RVCSettings = field(default_factory=RVCSettings)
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


class ControllableTalkNet2:
    """Thread-safe, fast, cross-vendor ControllableTalkNet 2.0 runtime engine."""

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
        self._srec: Optional[SpectrogramReconstructor] = None
        self._rvc_engine: Optional[RVCEngine] = None
        self._whisper: Optional[WhisperTranscriber] = None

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

            voc_p = vdir / "hifiganmodel"
            if not voc_p.exists():
                # Fallback to shared universal HiFi-GAN if voice skipped HiFi-GAN training (e.g. RVC-rendered voice)
                voc_p = self.models.ensure_shared_asset("hifigan_universal_g")

            conf_p = vdir / "config.json"
            voc = HiFiGANVocoder(voc_p, conf_p if conf_p.exists() else "config_v1", self.device)

            onnx_voc: Optional[OnnxVocoderSession] = None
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
    ) -> dict[str, Any]:
        """Extract cached F0 contour, detected musical key/scale, and waveform metadata for the UI Piano Roll."""
        t0 = time.perf_counter()
        audio_22k, _ = load_audio(audio_path, target_sr=22050, mono=True)
        ahash = hash_audio_array(audio_22k, 22050)
        cache_key = f"{ahash}|{pitch_extractor}"

        if cache_key in self._pitch_cache:
            self._pitch_cache.move_to_end(cache_key)
            pitch_res = self._pitch_cache[cache_key]
        else:
            pitch_res = self.get_pitch_extractor().extract_talknet_f0(audio_22k, method=pitch_extractor)
            self._pitch_cache[cache_key] = pitch_res
            while len(self._pitch_cache) > 32:
                self._pitch_cache.popitem(last=False)

        det_key, det_scale = detect_key_and_scale(pitch_res.f0_voiced)
        return {
            "audio_hash": ahash,
            "duration_sec": round(len(audio_22k) / 22050.0, 3),
            "frame_rate_hz": pitch_res.frame_rate_hz,
            "f0_hz": pitch_res.f0_voiced.tolist(),
            "f0_raw_hz": pitch_res.f0_raw.tolist(),
            "confidence": pitch_res.confidence.tolist(),
            "extractor": pitch_res.extractor,
            "detected_key": det_key,
            "detected_scale": det_scale,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def transcribe_reference(self, audio_path: str | Path, language: str = "en") -> dict[str, Any]:
        t0 = time.perf_counter()
        audio, sr = load_audio(audio_path, target_sr=16000, mono=True)
        res = self.get_whisper().transcribe(audio, sr, language=language, return_timestamps=False)
        return {
            "raw_text": res.raw_text,
            "transcript": res.normalized_text or res.raw_text,
            "oov_words": self.parser.find_oov_words(res.normalized_text or res.raw_text),
            "model_id": res.model_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def debug_pitch_wav(self, f0_hz: list[float] | np.ndarray) -> bytes:
        wav = synthesize_f0_preview(np.asarray(f0_hz, dtype=np.float32), sr=22050, hop_length=256)
        data, _ = save_audio_bytes(wav, 22050, fmt="wav")
        return data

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

    def generate(self, req: SynthesisRequest, save_history: bool = True) -> SynthesisResult:
        """Run full ControllableTalkNet 2.0 synthesis pipeline with detailed stage timings."""
        timings: dict[str, float] = {}
        t_total = time.perf_counter()

        if not req.transcript or not req.transcript.strip():
            raise ValueError("Transcript cannot be empty.")

        # 1) Load voice (cached in ms)
        t0 = time.perf_counter()
        bundle = self.load_voice(req.voice_id)
        timings["load_voice"] = round((time.perf_counter() - t0) * 1000.0, 1)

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
        with torch.inference_mode():
            if req.disable_reference:
                t0 = time.perf_counter()
                mel, _, f0_pred = bundle.spect.generate_spectrogram(
                    tokens=tokens_t,
                    speed=req.speed,
                    pitch_shift_semitones=req.pitch_shift_semitones,
                )
                f0_target_np = f0_pred[0].detach().cpu().numpy().astype(np.float32)
                timings["talknet"] = round((time.perf_counter() - t0) * 1000.0, 1)
            else:
                if not req.reference_audio_path:
                    raise ValueError("Reference audio is required unless disable_reference (DRA) is enabled.")

                t0 = time.perf_counter()
                audio_22k, _ = load_audio(req.reference_audio_path, target_sr=22050, mono=True)
                ahash = hash_audio_array(audio_22k, 22050)
                durs_np, align_score = self._get_cached_durations(audio_22k, ahash, token_ids)
                timings["align"] = round((time.perf_counter() - t0) * 1000.0, 1)

                t0 = time.perf_counter()
                if req.custom_f0_hz is not None and len(req.custom_f0_hz) > 0:
                    f0_np = np.asarray(req.custom_f0_hz, dtype=np.float32)
                else:
                    cache_key = f"{ahash}|{req.pitch_extractor}"
                    if cache_key in self._pitch_cache:
                        pitch_res = self._pitch_cache[cache_key]
                    else:
                        pitch_res = self.get_pitch_extractor().extract_talknet_f0(audio_22k, method=req.pitch_extractor)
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
                    f0_np, at_meta = autotune_f0_contour(f0_np, req.autotune)
                    detected_key, detected_scale = at_meta["key"], at_meta["scale"]
                else:
                    detected_key, detected_scale = detect_key_and_scale(f0_np)
                timings["autotune_pre"] = round((time.perf_counter() - t0) * 1000.0, 1)
                f0_target_np = f0_np

                t0 = time.perf_counter()
                durs_t = torch.from_numpy(durs_np).long().view(1, -1).to(self.device)
                f0_t = torch.from_numpy(f0_np).float().view(1, -1).to(self.device)
                mel = bundle.spect.force_spectrogram(tokens=tokens_t, durs=durs_t, f0=f0_t)
                timings["talknet"] = round((time.perf_counter() - t0) * 1000.0, 1)

            # 4) Vocoding (PyTorch or ONNX Runtime) + optional GPU/XPU srec
            t0 = time.perf_counter()
            if req.use_srec:
                srec, rec_voc = self._get_srec_stack()
                mel = srec.reconstruct(mel)
                audio, _ = rec_voc.vocode(mel, denoise_strength=req.denoise_strength)
                timings["srec_vocode"] = round((time.perf_counter() - t0) * 1000.0, 1)
            elif bundle.onnx_vocoder is not None and bundle.vocoder is not None:
                y_raw = bundle.onnx_vocoder.run(mel.detach().cpu().numpy()).reshape(-1)
                audio = np.clip(y_raw, -1.0, 1.0).astype(np.float32)
                timings["vocode_onnx"] = round((time.perf_counter() - t0) * 1000.0, 1)
            else:
                assert bundle.vocoder is not None
                audio, _ = bundle.vocoder.vocode(mel, denoise_strength=req.denoise_strength)
                timings["vocode"] = round((time.perf_counter() - t0) * 1000.0, 1)

        out_sr = 22050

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
            out_pitch = self.get_pitch_extractor().extract_talknet_f0(audio, method="rmvpe").f0_voiced
            audio = post_pitch_track_tdpsola(
                audio,
                sr=out_sr,
                source_f0=out_pitch,
                target_f0=f0_target_np,
                strength=req.autotune.post_strength,
            )
            timings["autotune_post"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # 7) RVC v2 Enhancement (40/48kHz neural timbre + Direct F0 Lock) OR 32kHz Super-Resolution
        if use_rvc:
            t0 = time.perf_counter()
            audio, out_sr = self.get_rvc_engine().convert(
                audio,
                out_sr,
                rvc_settings,
                locked_f0_hz=f0_target_np if (rvc_settings.f0_lock and not req.disable_reference) else None,
            )
            timings["rvc"] = round((time.perf_counter() - t0) * 1000.0, 1)
        elif req.use_superres:
            t0 = time.perf_counter()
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
            detected_key=detected_key,
            detected_scale=detected_scale,
            align_score=align_score,
            f0_used_hz=f0_target_np.tolist(),
            output_path=out_path_str,
            used_rvc=use_rvc,
        )

    def list_history(self, limit: int = 40) -> list[dict[str, Any]]:
        out_dir = Path(self.config.outputs_dir)
        if not out_dir.exists():
            return []
        metas = sorted(out_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        items: list[dict[str, Any]] = []
        for mp in metas[:limit]:
            try:
                items.append(json.loads(mp.read_text(encoding="utf-8")))
            except Exception:
                continue
        return items

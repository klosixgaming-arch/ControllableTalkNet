"""VAD slicing, 48kHz master + 22.05kHz TalkNet audio prep, Whisper transcription, CTC alignment scoring, and OOV flagging."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import scipy.signal
import soundfile as sf

from talknet2.audio.io import load_audio, normalize_loudness, resample_audio
from talknet2.models.aligner import QuartzNetAligner
from talknet2.models.vocab import ArpabetTextParser, normalize_spoken_text
from talknet2.whisper_asr import WhisperTranscriber


@dataclass
class DatasetClip:
    id: str
    filename: str
    duration_sec: float
    text: str = ""
    raw_text: str = ""
    oov_words: list[str] | None = None
    align_score: Optional[float] = None
    peak: float = 0.0
    flags: list[str] | None = None
    enabled: bool = True


_KNOWN_WHISPER_HALLUCINATIONS = {
    "thank you.",
    "thank you",
    "thank you for watching.",
    "thanks for watching.",
    "thanks for watching",
    "subtitles by",
    "you",
    "...",
    "bye.",
    "mbc",
}


def _is_hallucination_text(text: str, duration_sec: float = 0.0) -> bool:
    """Detect Whisper hallucinations: boilerplate phrases, impossible char rate, or repetitive loops."""
    clean = (text or "").strip()
    if not clean:
        return False
    if clean.lower() in _KNOWN_WHISPER_HALLUCINATIONS:
        return True
    if duration_sec > 0.0 and (len(clean) / max(float(duration_sec), 0.5)) > 38.0:
        return True

    words = re.findall(r"[a-z']+", clean.lower())
    if len(words) >= 6:
        run = 1
        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                run += 1
                if run >= 6:
                    return True
            else:
                run = 1

    if len(words) >= 12:
        pair_run = 1
        for i in range(2, len(words), 2):
            if i + 1 < len(words) and words[i : i + 2] == words[i - 2 : i]:
                pair_run += 1
                if pair_run >= 5:
                    return True
            else:
                pair_run = 1
        if (len(set(words)) / float(len(words))) < 0.20:
            return True

    return False


def _slice_by_energy_vad(
    audio: np.ndarray,
    sr: int,
    min_sec: float = 1.5,
    max_sec: float = 9.5,
    silence_db: float = -38.0,
    min_silence_sec: float = 0.30,
    pad_sec: float = 0.12,
) -> list[np.ndarray]:
    """Fast, deterministic RMS-energy VAD slicer splitting long audio on natural speech/singing pauses."""
    if audio.size < int(min_sec * sr):
        return [audio] if audio.size >= int(0.5 * sr) else []

    hop = max(1, int(sr * 0.02))  # 20 ms frames
    win = hop * 2
    n_frames = max(1, (len(audio) - win) // hop + 1)

    # Vectorized RMS envelope
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = audio[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    peak = float(np.max(rms)) + 1e-8
    thresh = peak * (10.0 ** (silence_db / 20.0))
    is_speech = rms >= thresh

    # Group speech runs separated by >= min_silence_sec
    min_sil_frames = max(1, int(round(min_silence_sec / 0.02)))
    segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    sil_count = 0

    for i, sp in enumerate(is_speech):
        if sp:
            if not in_seg:
                in_seg = True
                seg_start = i
            sil_count = 0
        else:
            if in_seg:
                sil_count += 1
                if sil_count >= min_sil_frames:
                    segments.append((seg_start, i - sil_count + 1))
                    in_seg = False
                    sil_count = 0
    if in_seg:
        segments.append((seg_start, n_frames))

    if not segments:
        return []

    # Merge very short adjacent segments up to max_sec, and split overly long ones at quietest local frame
    merged: list[tuple[int, int]] = []
    min_f = int(round(min_sec / 0.02))
    max_f = int(round(max_sec / 0.02))

    cur_s, cur_e = segments[0]
    for s, e in segments[1:]:
        if (cur_e - cur_s) < min_f and (e - cur_s) <= max_f:
            cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    final_ranges: list[tuple[int, int]] = []
    for s, e in merged:
        while (e - s) > max_f:
            # Find quietest point between 50% and 100% of max_f
            search_lo = s + max_f // 2
            search_hi = min(e, s + max_f)
            split_pt = search_lo + int(np.argmin(rms[search_lo:search_hi]))
            if split_pt <= s + min_f // 2:
                split_pt = s + max_f
            final_ranges.append((s, split_pt))
            s = split_pt
        if (e - s) >= max(25, min_f // 2):  # at least 0.5s
            final_ranges.append((s, e))

    pad_samp = int(round(pad_sec * sr))
    fade_samp = int(round(0.015 * sr))
    clips: list[np.ndarray] = []
    for s, e in final_ranges:
        a0 = max(0, s * hop - pad_samp)
        a1 = min(len(audio), e * hop + win + pad_samp)
        chunk = audio[a0:a1].copy()
        if len(chunk) < int(0.5 * sr):
            continue
        # Smooth 15ms edge fade to prevent clicks
        f = min(fade_samp, len(chunk) // 4)
        if f > 1:
            ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
            chunk[:f] *= ramp
            chunk[-f:] *= ramp[::-1]
        clips.append(chunk)
    return clips


def _clean_audio_48k(audio: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Clean raw audio at 48 kHz: remove NaN/Inf, DC offset, and sub-30 Hz mic rumble."""
    wav = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    if wav.size == 0:
        return wav
    wav = (wav - float(np.mean(wav))).astype(np.float32)
    if wav.size > 64:
        try:
            sos = scipy.signal.butter(2, 30.0 / (float(sr) / 2.0), btype="highpass", output="sos")
            wav = scipy.signal.sosfiltfilt(sos, wav).astype(np.float32)
        except Exception:
            pass
    return np.nan_to_num(wav, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return slug or "voice_project"


class DatasetProject:
    """Manages one training voice dataset with both 48kHz (RVC) and 22.05kHz (TalkNet) sliced wavs."""

    def __init__(self, training_root: Path, name: str):
        self.slug = _safe_slug(name)
        self.root = Path(training_root) / self.slug
        self.raw_dir = self.root / "raw"
        self.wavs_48k = self.root / "wavs_48k"
        self.wavs_22k = self.root / "wavs_22k"
        self.manifest_path = self.root / "clips.json"
        for d in (self.root, self.raw_dir, self.wavs_48k, self.wavs_22k):
            d.mkdir(parents=True, exist_ok=True)

    def save_raw_file(self, filename: str, data: bytes) -> Path:
        clean_name = Path(filename).name
        dest = self.raw_dir / clean_name
        dest.write_bytes(data)
        return dest

    def list_raw_files(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.raw_dir.iterdir()):
            if p.is_file():
                out.append({"name": p.name, "size_mb": round(p.stat().st_size / (1024 * 1024), 2)})
        return out

    def load_clips(self) -> list[DatasetClip]:
        if not self.manifest_path.exists():
            return []
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return [DatasetClip(**item) for item in raw]

    def save_clips(self, clips: list[DatasetClip]) -> None:
        self.manifest_path.write_text(
            json.dumps([asdict(c) for c in clips], indent=2),
            encoding="utf-8",
        )

    def get_stats(
        self,
        device_mem_gb: Optional[float] = None,
        is_shared_mem: bool = False,
    ) -> dict[str, Any]:
        raw_files = self.list_raw_files()
        clips = self.load_clips()
        enabled = [c for c in clips if c.enabled]
        total_sec = sum(c.duration_sec for c in enabled)
        transcribed = sum(1 for c in enabled if c.text.strip())
        flagged = sum(1 for c in enabled if c.flags)

        warnings: list[str] = []
        if not raw_files and not clips:
            warnings.append("Upload raw voice recordings in Step 1 to begin.")
        elif total_sec < 120:
            warnings.append("Under 2 minutes of audio: fine for a quick RVC/TalkNet test; 10+ minutes is ideal.")
        elif total_sec < 600:
            warnings.append("Under 10 minutes of audio: great for 48 kHz RVC v2! Keep Warm-Start on for TalkNet.")

        if total_sec < 120.0:
            quality_tier = "Quick Test"
        elif total_sec < 600.0:
            quality_tier = "Good"
        else:
            quality_tier = "Studio Grade"

        if total_sec < 60.0:
            rec_preset = "quick"
        elif total_sec < 900.0:
            rec_preset = "standard"
        else:
            rec_preset = "best"

        # Hardware-safe batch size recommendations (safe on Intel Arc shared RAM & 8GB GPUs)
        if device_mem_gb is None or device_mem_gb <= 0:
            rec_bs, rec_rvc_bs = 4, 2
        elif is_shared_mem or device_mem_gb < 16.0:
            rec_bs, rec_rvc_bs = 8, 4
        else:
            rec_bs, rec_rvc_bs = 16, 4

        n_en = max(len(enabled), 1)
        return {
            "project": self.slug,
            "raw_files": raw_files,
            "total_clips": len(clips),
            "enabled_clips": len(enabled),
            "transcribed_clips": transcribed,
            "flagged_clips": flagged,
            "total_minutes": round(total_sec / 60.0, 2),
            "total_seconds": round(total_sec, 1),
            "has_raw": len(raw_files) > 0,
            "has_clips": len(clips) > 0,
            "has_transcripts": transcribed > 0,
            "ready_for_rvc": len(enabled) >= 1 and total_sec >= 2.0,
            "ready_for_talknet": transcribed >= 1 and total_sec >= 2.0,
            "quality_tier": quality_tier,
            "recommended_preset": rec_preset,
            "recommended_batch_size": min(rec_bs, n_en),
            "recommended_rvc_batch_size": min(rec_rvc_bs, n_en),
            "warnings": warnings,
        }

    def auto_clean_clips(self) -> dict[str, Any]:
        """Automatically disable unusable clips (empty text, Whisper hallucinations, severe alignment failures)."""
        clips = self.load_clips()
        if not clips:
            return {"disabled_count": 0, "stats": self.get_stats()}

        bad_flags = {"empty_text", "hallucination", "too_short"}
        disabled_now = 0
        for c in clips:
            c_flags = list(c.flags or [])
            if _is_hallucination_text(c.text, c.duration_sec) and "hallucination" not in c_flags:
                c_flags.append("hallucination")
                c.flags = c_flags
            is_bad = bool(set(c_flags) & bad_flags) or not c.text.strip()
            if c.align_score is not None and c.align_score < -5.0:
                is_bad = True
            if is_bad and c.enabled:
                c.enabled = False
                disabled_now += 1

        # Safety guard: never leave 0 enabled clips if at least one clip has non-empty text
        if not any(c.enabled for c in clips):
            texted = [c for c in clips if c.text.strip()] or clips
            best = sorted(
                texted,
                key=lambda x: (x.align_score if x.align_score is not None else -10.0, x.duration_sec),
                reverse=True,
            )[: max(1, min(3, len(texted)))]
            for b in best:
                b.enabled = True
                disabled_now = max(0, disabled_now - 1)

        self.save_clips(clips)
        return {"disabled_count": disabled_now, "stats": self.get_stats()}

    def slice_all_raw(
        self,
        min_sec: float = 1.5,
        max_sec: float = 9.5,
        silence_db: float = -38.0,
        progress_cb: Optional[Callable[[dict], None]] = None,
    ) -> list[DatasetClip]:
        """Slice all uploaded raw files into paired 48kHz master + 22.05kHz TalkNet wav clips."""
        raw_files = [p for p in sorted(self.raw_dir.iterdir()) if p.is_file()]
        if not raw_files:
            raise RuntimeError("No raw audio files uploaded yet. Drop audio files in Step 1 first.")

        # Clear previous sliced wavs cleanly
        for d in (self.wavs_48k, self.wavs_22k):
            for old in d.glob("*.wav"):
                old.unlink(missing_ok=True)

        clips: list[DatasetClip] = []
        skipped_files: list[str] = []
        clip_idx = 0

        for fi, rp in enumerate(raw_files):
            if progress_cb:
                progress_cb(
                    {
                        "stage": "slice",
                        "message": f"Slicing {rp.name} ({fi + 1}/{len(raw_files)})",
                        "progress": fi / max(len(raw_files), 1),
                    }
                )
            try:
                audio_48k, _ = load_audio(rp, target_sr=48000, mono=True)
            except Exception as exc:
                skipped_files.append(rp.name)
                if progress_cb:
                    progress_cb({"stage": "slice_warn", "message": f"Skipped unreadable file {rp.name}: {exc}"})
                continue

            audio_48k = _clean_audio_48k(audio_48k, 48000)
            if audio_48k.size < int(0.5 * 48000) or float(np.max(np.abs(audio_48k))) <= 1e-5:
                skipped_files.append(rp.name)
                if progress_cb:
                    progress_cb({"stage": "slice_warn", "message": f"Skipped near-silent/too-short file {rp.name}"})
                continue

            chunks = _slice_by_energy_vad(
                audio_48k,
                sr=48000,
                min_sec=min_sec,
                max_sec=max_sec,
                silence_db=silence_db,
            )
            # Adaptive fallback on quiet or short clips so valid recordings never vanish
            if not chunks:
                chunks = _slice_by_energy_vad(
                    audio_48k,
                    sr=48000,
                    min_sec=min(min_sec, 0.8),
                    max_sec=max_sec,
                    silence_db=silence_db - 12.0,
                )
            if not chunks and len(audio_48k) <= int(max_sec * 48000):
                chunks = [audio_48k.copy()]

            for ch in chunks:
                clip_idx += 1
                cid = f"clip_{clip_idx:04d}"
                fname = f"{cid}.wav"
                peak = float(np.max(np.abs(ch))) if ch.size else 0.0
                flags: list[str] = []
                if peak >= 0.99:
                    flags.append("clipping")
                dur = len(ch) / 48000.0
                if dur < 1.0:
                    flags.append("too_short")
                elif dur > 11.0:
                    flags.append("too_long")

                norm_48k = normalize_loudness(ch, target_peak_db=-1.5)
                sf.write(str(self.wavs_48k / fname), norm_48k, 48000, subtype="PCM_16")

                norm_22k = resample_audio(norm_48k, 48000, 22050)
                sf.write(str(self.wavs_22k / fname), norm_22k, 22050, subtype="PCM_16")

                clips.append(
                    DatasetClip(
                        id=cid,
                        filename=fname,
                        duration_sec=round(dur, 2),
                        peak=round(peak, 3),
                        flags=flags,
                        oov_words=[],
                        enabled=("too_short" not in flags),
                    )
                )

        if not clips:
            raise RuntimeError(
                "No usable speech/singing segments were found in the uploaded audio"
                + (f" (skipped: {', '.join(skipped_files)})." if skipped_files else ".")
            )

        self.save_clips(clips)
        if progress_cb:
            msg = f"Created {len(clips)} clips (48 kHz + 22.05 kHz)"
            if skipped_files:
                msg += f" | skipped {len(skipped_files)} file(s)"
            progress_cb({"stage": "slice_done", "message": msg, "progress": 1.0})
        return clips

    def transcribe_and_score(
        self,
        whisper: WhisperTranscriber,
        parser: ArpabetTextParser,
        aligner: Optional[QuartzNetAligner] = None,
        language: str = "en",
        whisper_model: Optional[str] = None,
        progress_cb: Optional[Callable[[dict], None]] = None,
    ) -> list[DatasetClip]:
        """Auto-transcribe clips with cross-vendor Whisper, check OOV words, and score CTC alignment."""
        clips = self.load_clips()
        if not clips:
            raise RuntimeError("No sliced clips found. Run Auto-Slice (Step 2) first.")
        total = max(len(clips), 1)

        for i, c in enumerate(clips):
            wav_p = self.wavs_22k / c.filename
            if not wav_p.exists():
                continue
            wav_22k, _ = load_audio(wav_p, target_sr=22050, mono=True)
            res = whisper.transcribe(wav_22k, 22050, language=language, model_id=whisper_model)
            c.raw_text = res.raw_text
            c.text = res.normalized_text or res.raw_text

            flags = [f for f in (c.flags or []) if f not in ("empty_text", "hallucination", "low_alignment", "oov")]
            if not c.text.strip():
                flags.append("empty_text")
                c.enabled = False
            elif _is_hallucination_text(c.text, c.duration_sec):
                flags.append("hallucination")
                c.enabled = False

            oov = parser.find_oov_words(c.text)
            c.oov_words = oov
            if oov:
                flags.append("oov")

            if aligner is not None and c.text.strip():
                try:
                    toks, _ = parser.encode(c.text)
                    if toks:
                        _, score = aligner.align(wav_22k, toks)
                        c.align_score = round(float(score), 3)
                        if score < -3.5:
                            flags.append("low_alignment")
                        if score < -6.5:
                            c.enabled = False
                except Exception:
                    c.align_score = -99.0
                    flags.append("low_alignment")
                    c.enabled = False

            c.flags = flags
            if progress_cb:
                progress_cb(
                    {
                        "stage": "transcribe",
                        "message": f"Transcribed {i + 1}/{len(clips)}: {c.text[:48]}",
                        "progress": (i + 1) / total,
                    }
                )

        # Safety guard: never auto-disable every clip if at least one clip got non-empty text
        if clips and not any(c.enabled for c in clips):
            texted = [c for c in clips if c.text.strip()] or clips
            best = sorted(
                texted,
                key=lambda x: (x.align_score if x.align_score is not None else -10.0, x.duration_sec),
                reverse=True,
            )[: max(1, min(3, len(texted)))]
            for b in best:
                b.enabled = True

        self.save_clips(clips)
        return clips

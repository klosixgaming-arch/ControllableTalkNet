"""VAD slicing, 48kHz master + 22.05kHz TalkNet audio prep, Whisper transcription, CTC alignment scoring, and OOV flagging."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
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

    def get_stats(self) -> dict[str, Any]:
        clips = self.load_clips()
        enabled = [c for c in clips if c.enabled]
        total_sec = sum(c.duration_sec for c in enabled)
        transcribed = sum(1 for c in enabled if c.text.strip())
        flagged = sum(1 for c in enabled if c.flags)
        warnings: list[str] = []
        if total_sec < 120:
            warnings.append("Under 2 minutes of audio: fine for a quick RVC test, but TalkNet works best with 10+ minutes.")
        elif total_sec < 600:
            warnings.append("Under 10 minutes of audio: great for RVC v2! For TalkNet, consider warm-starting from an existing TalkNet model.")
        return {
            "project": self.slug,
            "raw_files": self.list_raw_files(),
            "total_clips": len(clips),
            "enabled_clips": len(enabled),
            "transcribed_clips": transcribed,
            "flagged_clips": flagged,
            "total_minutes": round(total_sec / 60.0, 2),
            "total_seconds": round(total_sec, 1),
            "warnings": warnings,
        }

    def slice_all_raw(
        self,
        min_sec: float = 1.5,
        max_sec: float = 9.5,
        silence_db: float = -38.0,
        progress_cb: Optional[Callable[[dict], None]] = None,
    ) -> list[DatasetClip]:
        """Slice all uploaded raw files into paired 48kHz master + 22.05kHz TalkNet wav clips."""
        # Clear previous sliced wavs cleanly
        for d in (self.wavs_48k, self.wavs_22k):
            for old in d.glob("*.wav"):
                old.unlink(missing_ok=True)

        raw_files = [p for p in sorted(self.raw_dir.iterdir()) if p.is_file()]
        clips: list[DatasetClip] = []
        clip_idx = 0

        for fi, rp in enumerate(raw_files):
            if progress_cb:
                progress_cb({"stage": "slice", "message": f"Slicing {rp.name} ({fi + 1}/{len(raw_files)})", "progress": fi / max(len(raw_files), 1)})
            audio_48k, _ = load_audio(rp, target_sr=48000, mono=True)
            chunks = _slice_by_energy_vad(
                audio_48k,
                sr=48000,
                min_sec=min_sec,
                max_sec=max_sec,
                silence_db=silence_db,
            )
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

        self.save_clips(clips)
        if progress_cb:
            progress_cb({"stage": "slice_done", "message": f"Created {len(clips)} clips (48 kHz + 22.05 kHz)", "progress": 1.0})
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
        total = max(len(clips), 1)
        hallucinations = {
            "thank you.",
            "thank you for watching.",
            "thanks for watching.",
            "subtitles by",
            "you",
        }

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
            elif c.text.strip().lower() in hallucinations:
                flags.append("hallucination")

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
                except Exception:
                    c.align_score = -99.0
                    flags.append("low_alignment")

            c.flags = flags
            if progress_cb:
                progress_cb(
                    {
                        "stage": "transcribe",
                        "message": f"Transcribed {i + 1}/{len(clips)}: {c.text[:48]}",
                        "progress": (i + 1) / total,
                    }
                )

        self.save_clips(clips)
        return clips

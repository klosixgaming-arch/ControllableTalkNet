"""Fast cross-platform audio loading, resampling (soxr/scipy), and WAV/FLAC/MP3 export."""

from __future__ import annotations

import hashlib
import io
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.signal
import soundfile as sf


def _find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for cand in (
        Path(r"A:\TalkNetOffline\ffmpeg\bin\ffmpeg.exe"),
        Path(r"A:\TalkNetOffline\ffmpeg\ffmpeg.exe"),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    ):
        if cand.exists():
            return str(cand)
    return None


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Fast, mastering-grade resampling using soxr (with scipy polyphase fallback)."""
    audio = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr or audio.size == 0:
        return audio
    try:
        import soxr

        return soxr.resample(audio, orig_sr, target_sr, quality="HQ").astype(np.float32)
    except Exception:
        g = math.gcd(int(orig_sr), int(target_sr))
        return scipy.signal.resample_poly(audio, int(target_sr) // g, int(orig_sr) // g).astype(np.float32)


def load_audio(
    path_or_bytes: str | Path | bytes,
    target_sr: Optional[int] = None,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load WAV/FLAC/OGG/MP3/M4A/AAC cleanly to float32 [-1, 1]."""
    audio: Optional[np.ndarray] = None
    sr: int = 0

    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            audio, sr = sf.read(io.BytesIO(path_or_bytes), dtype="float32", always_2d=False)
        else:
            audio, sr = sf.read(str(path_or_bytes), dtype="float32", always_2d=False)
    except Exception:
        # Fallback to ffmpeg for m4a/aac/mp4/webm/opus/wma/etc.
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError(
                "Could not decode audio via soundfile and ffmpeg was not found on PATH."
            )
        with tempfile.TemporaryDirectory() as td:
            if isinstance(path_or_bytes, (bytes, bytearray)):
                in_p = Path(td) / "input.bin"
                in_p.write_bytes(bytes(path_or_bytes))
            else:
                in_p = Path(path_or_bytes)
            out_p = Path(td) / "decoded.wav"
            cmd = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(in_p),
                "-acodec",
                "pcm_f32le",
            ]
            if mono:
                cmd += ["-ac", "1"]
            if target_sr:
                cmd += ["-ar", str(target_sr)]
            cmd.append(str(out_p))
            subprocess.run(cmd, check=True)
            audio, sr = sf.read(str(out_p), dtype="float32", always_2d=False)

    assert audio is not None
    if mono and audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)

    if target_sr is not None and sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr

    # Replace any NaN/inf safely
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return audio, int(sr)


def save_audio_bytes(
    audio: np.ndarray,
    sr: int,
    fmt: str = "wav",
    target_sr: Optional[int] = None,
) -> tuple[bytes, str]:
    """Encode float32 audio to WAV, FLAC, or MP3 bytes. Returns (bytes, mime_type)."""
    fmt = fmt.lower().lstrip(".")
    if target_sr is not None and target_sr != sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr
    audio = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)

    if fmt in ("wav", "flac", "ogg"):
        buf = io.BytesIO()
        subtype = "PCM_16" if fmt in ("wav", "flac") else None
        sf.write(buf, audio, sr, format=fmt.upper(), subtype=subtype)
        mime = {"wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg"}[fmt]
        return buf.getvalue(), mime

    if fmt == "mp3":
        # Try soundfile MP3 first (libsndfile >= 1.1 supports MPEG), fallback to ffmpeg
        try:
            buf = io.BytesIO()
            sf.write(buf, audio, sr, format="MP3")
            return buf.getvalue(), "audio/mpeg"
        except Exception:
            ffmpeg = _find_ffmpeg()
            if not ffmpeg:
                raise RuntimeError("MP3 export requires ffmpeg or libsndfile with MP3 support.")
            with tempfile.TemporaryDirectory() as td:
                in_p = Path(td) / "in.wav"
                out_p = Path(td) / "out.mp3"
                sf.write(str(in_p), audio, sr, subtype="PCM_16")
                subprocess.run(
                    [ffmpeg, "-y", "-v", "error", "-i", str(in_p), "-b:a", "192k", str(out_p)],
                    check=True,
                )
                return out_p.read_bytes(), "audio/mpeg"

    raise ValueError(f"Unsupported audio format: {fmt}")


def normalize_loudness(audio: np.ndarray, target_peak_db: float = -1.0) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-6:
        return audio
    target_lin = 10.0 ** (target_peak_db / 20.0)
    return np.clip(audio * (target_lin / peak), -1.0, 1.0).astype(np.float32)


def hash_audio_array(audio: np.ndarray, sr: int) -> str:
    h = hashlib.sha256()
    h.update(str(sr).encode("ascii"))
    h.update(np.asarray(audio, dtype=np.float32).tobytes())
    return h.hexdigest()[:20]

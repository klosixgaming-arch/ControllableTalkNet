"""Shared target voice prompt builder (clean ~11s speaker prompt from dataset clips) and History saver."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import librosa
import numpy as np
import soundfile as sf

from talknet2.audio.io import load_audio, normalize_loudness, resample_audio, save_audio_bytes
from talknet2.config import AppConfig
from talknet2.training.dataset_prep import DatasetProject, _is_hallucination_text

if TYPE_CHECKING:
    from talknet2.pipeline import ControllableTalkNet2

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".webm"}


def _estimate_median_f0(audio_22k: np.ndarray, sr: int = 22050) -> float:
    """Fast CPU median F0 estimate via librosa.yin for automatic speaker-outlier rejection."""
    try:
        f0 = librosa.yin(audio_22k.astype(np.float32), fmin=55.0, fmax=800.0, sr=sr, frame_length=1024, hop_length=256)
        rms = librosa.feature.rms(y=audio_22k, frame_length=1024, hop_length=256)[0]
        n = min(len(f0), len(rms))
        f0, rms = f0[:n], rms[:n]
        voiced = f0[(f0 > 60.0) & (f0 < 780.0) & (rms > float(np.max(rms) * 0.12))]
        if voiced.size >= 8:
            return float(np.median(voiced))
    except Exception:
        pass
    return 0.0


def build_or_get_project_prompt(
    training_dir: Path,
    slug: str,
    target_sec: float = 11.0,
    max_sec: float = 14.5,
    force_rebuild: bool = False,
) -> Path:
    """Build or return a cached clean ~11s 48 kHz mono voice prompt WAV from a training dataset project."""
    proj = DatasetProject(Path(training_dir), slug)
    cache_wav = proj.root / "voice_prompt_ref.wav"
    if cache_wav.exists() and not force_rebuild and cache_wav.stat().st_size > 16000:
        return cache_wav

    clips = proj.load_clips()
    enabled = [c for c in clips if c.enabled]
    if not enabled:
        enabled = list(clips)

    bad_flags = {"hallucination", "clipping", "low_alignment", "too_short", "empty_text"}
    clean = [
        c
        for c in enabled
        if not _is_hallucination_text(c.text, c.duration_sec)
        and not (bad_flags & set(c.flags or []))
        and 1.6 <= float(c.duration_sec or 0.0) <= 8.5
    ]
    if len(clean) < 2:
        clean = [c for c in enabled if not _is_hallucination_text(c.text, c.duration_sec)] or enabled

    candidates: list[dict[str, Any]] = []
    for c in clean:
        p48 = proj.wavs_48k / c.filename
        p22 = proj.wavs_22k / c.filename
        wav_p = p48 if p48.exists() else p22
        if not wav_p.exists():
            continue
        wav_22, _ = load_audio(wav_p, target_sr=22050, mono=True)
        med_f0 = _estimate_median_f0(wav_22, sr=22050)
        align = float(c.align_score) if c.align_score is not None else -0.5
        dur = float(c.duration_sec or (len(wav_22) / 22050.0))
        candidates.append({"clip": c, "path": wav_p, "med_f0": med_f0, "align": align, "dur": dur})

    # If metadata clips weren't present yet, scan raw wavs_48k / wavs_22k directly
    if not candidates:
        raw_dir = proj.wavs_48k if proj.wavs_48k.exists() else proj.wavs_22k
        if raw_dir.exists():
            for wp in sorted(raw_dir.glob("*.wav"))[:30]:
                wav_22, _ = load_audio(wp, target_sr=22050, mono=True)
                candidates.append(
                    {
                        "clip": None,
                        "path": wp,
                        "med_f0": _estimate_median_f0(wav_22, 22050),
                        "align": 0.0,
                        "dur": len(wav_22) / 22050.0,
                    }
                )

    if not candidates:
        raise FileNotFoundError(f"No audio clips found in training project '{slug}'.")

    # Reject wrong-speaker pitch outliers (e.g. male narrator inside a female dataset)
    f0_vals = [it["med_f0"] for it in candidates if it["med_f0"] > 0]
    if len(f0_vals) >= 4:
        spk_med = float(np.median(f0_vals))
        inliers = [it for it in candidates if it["med_f0"] <= 0 or (spk_med * 0.55 <= it["med_f0"] <= spk_med * 1.9)]
        if inliers:
            candidates = inliers

    # Prefer highest alignment + mid-length (2.5s - 6.0s) clips for crisp timbre + cadence representation
    candidates.sort(
        key=lambda it: (
            round(it["align"], 3),
            -abs(it["dur"] - 4.2),
        ),
        reverse=True,
    )

    sr_out = 48000
    gap = np.zeros(int(0.12 * sr_out), dtype=np.float32)
    fade_len = int(0.012 * sr_out)
    chunks: list[np.ndarray] = []
    acc_sec = 0.0

    for it in candidates:
        y, _ = load_audio(it["path"], target_sr=sr_out, mono=True)
        try:
            y, _ = librosa.effects.trim(y, top_db=36)
        except Exception:
            pass
        if len(y) < int(0.6 * sr_out):
            continue
        dur = len(y) / float(sr_out)
        if acc_sec > 4.0 and acc_sec + dur > max_sec:
            continue
        if len(y) > 2 * fade_len:
            fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            y = y.copy()
            y[:fade_len] *= fade
            y[-fade_len:] *= fade[::-1]
        if chunks:
            chunks.append(gap)
            acc_sec += len(gap) / float(sr_out)
        chunks.append(y.astype(np.float32))
        acc_sec += dur
        if acc_sec >= target_sec:
            break

    if not chunks:
        raise RuntimeError(f"Could not assemble clean audio prompt for project '{slug}'.")

    combined = np.concatenate(chunks)
    if len(combined) > int(max_sec * sr_out):
        combined = combined[: int(max_sec * sr_out)]
    combined = normalize_loudness(combined, target_peak_db=-1.5)

    cache_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = cache_wav.with_suffix(".wav.tmp")
    sf.write(str(tmp_wav), combined, sr_out, format="WAV", subtype="PCM_16")
    tmp_wav.replace(cache_wav)
    return cache_wav


def list_voice_prompts(config: AppConfig) -> list[dict[str, Any]]:
    """List available target voice prompt sources (training projects, uploaded prompts, and reference clips)."""
    items: list[dict[str, Any]] = []

    troot = Path(config.training_dir)
    if troot.exists():
        for d in sorted(troot.iterdir()):
            if not d.is_dir():
                continue
            has_wavs = (d / "wavs_48k").exists() or (d / "wavs_22k").exists()
            if not has_wavs:
                continue
            cached = (d / "voice_prompt_ref.wav").exists()
            items.append(
                {
                    "id": f"project:{d.name}",
                    "name": d.name,
                    "kind": "project",
                    "label": f"{d.name} [Dataset Clean ~11s Prompt]",
                    "cached": cached,
                }
            )

    pdir = Path(config.reference_dir) / "voice_prompts"
    if pdir.exists():
        for p in sorted(pdir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                items.append(
                    {
                        "id": f"prompt:{p.name}",
                        "name": p.stem,
                        "kind": "prompt",
                        "label": f"{p.name} [Uploaded Target Voice]",
                        "cached": True,
                    }
                )

    rdir = Path(config.reference_dir)
    if rdir.exists():
        for p in sorted(rdir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                items.append(
                    {
                        "id": f"ref:{p.name}",
                        "name": p.stem,
                        "kind": "ref",
                        "label": f"{p.name} [Reference Clip]",
                        "cached": True,
                    }
                )

    return items


def resolve_voice_prompt(config: AppConfig, target_id_or_path: str) -> tuple[Path, str]:
    """Resolve a target voice prompt specifier (`project:...`, `prompt:...`, `ref:...`, or file path)."""
    spec = (target_id_or_path or "").strip()
    if not spec:
        raise ValueError("Target voice prompt is required.")

    if spec.startswith("project:"):
        slug = spec[len("project:") :].strip()
        p = build_or_get_project_prompt(Path(config.training_dir), slug)
        return p, slug

    if spec.startswith("prompt:"):
        fname = Path(spec[len("prompt:") :].strip()).name
        p = Path(config.reference_dir) / "voice_prompts" / fname
        if not p.exists():
            raise FileNotFoundError(f"Uploaded target voice prompt not found: {fname}")
        return p, p.stem

    if spec.startswith("ref:"):
        fname = Path(spec[len("ref:") :].strip()).name
        p = Path(config.reference_dir) / fname
        if not p.exists():
            raise FileNotFoundError(f"Reference clip not found: {fname}")
        return p, p.stem

    direct = Path(spec)
    if direct.exists() and direct.is_file():
        return direct, direct.stem
    raise FileNotFoundError(f"Target voice prompt not found: {spec}")


def save_nextgen_history(
    engine: "ControllableTalkNet2",
    audio: np.ndarray,
    sr: int,
    voice_name: str,
    transcript: str,
    engine_tag: str,
    settings: dict[str, Any],
    timings_ms: dict[str, float],
    use_novasr: bool = True,
    output_format: str = "mp3",
    output_sample_rate: Optional[int] = 48000,
    normalize: bool = True,
) -> dict[str, Any]:
    """Optionally upsample via 48 kHz NovaSR, normalize, save file to outputs/, and record History JSON."""
    t_save_start = time.perf_counter()
    native_sr = int(sr)
    out_audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    out_sr = native_sr

    if use_novasr and out_sr < 44100:
        t0 = time.perf_counter()
        try:
            out_audio, out_sr = engine._get_novasr().superres(out_audio, out_sr)
            timings_ms["superres_novasr"] = round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception:
            out_audio = resample_audio(out_audio, out_sr, 48000)
            out_sr = 48000
            timings_ms["resample_48k"] = round((time.perf_counter() - t0) * 1000.0, 1)

    if normalize:
        out_audio = normalize_loudness(out_audio, target_peak_db=-1.0)

    ext = (output_format or "mp3").lower().lstrip(".")
    final_sr = int(output_sample_rate) if output_sample_rate else out_sr
    out_bytes, _ = save_audio_bytes(out_audio, out_sr, fmt=ext, target_sr=output_sample_rate)

    out_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(engine.config.outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{out_id}.{ext}"
    out_file.write_bytes(out_bytes)

    timings_ms["export"] = round((time.perf_counter() - t_save_start) * 1000.0, 1)
    timings_ms["total"] = round(sum(v for k, v in timings_ms.items() if k != "total"), 1)

    meta = {
        "id": out_id,
        "timestamp": int(time.time()),
        "voice_id": settings.get("target_voice") or voice_name,
        "voice_name": voice_name,
        "transcript": transcript,
        "arpa": f"({engine_tag})",
        "filename": out_file.name,
        "sample_rate": final_sr,
        "native_sample_rate": native_sr,
        "duration_sec": round(len(out_audio) / float(out_sr), 2),
        "timings_ms": timings_ms,
        "used_rvc": False,
        "engine": engine_tag,
        "settings": settings,
    }
    (out_dir / f"{out_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "id": out_id,
        "audio_url": f"/api/outputs/{out_file.name}",
        "filename": out_file.name,
        "sample_rate": final_sr,
        "native_sample_rate": native_sr,
        "duration_sec": meta["duration_sec"],
        "voice_name": voice_name,
        "engine": engine_tag,
        "timings_ms": timings_ms,
    }

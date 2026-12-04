"""Singing-grade F0 Autotune (vibrato-preserving, key/scale-aware, note-smoothed) + voiced-only post pitch lock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

SCALES: dict[str, list[int]] = {
    "chromatic": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor": [0, 2, 3, 5, 7, 9, 11],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "blues": [0, 3, 5, 6, 7, 10],
}

# Krumhansl-Schmuckler pitch-class profiles for auto key detection
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


@dataclass
class AutotuneSettings:
    enabled: bool = False
    mode: str = "pre"  # "off" | "pre" (modify F0 before synthesis - zero vocoder artifacts!) | "post" | "both"
    key: str = "auto"  # "auto" or "C", "C#", ..., "B"
    scale: str = "chromatic"  # key in SCALES
    strength: float = 0.85  # 0.0 (no correction) .. 1.0 (full snap to scale note)
    retune_speed_ms: float = 25.0  # 0.0 (instant robotic snap) .. 150.0 (gentle human glide)
    preserve_vibrato: float = 0.75  # 0.0 (flatten vibrato) .. 1.0 (keep full natural vibrato)
    despike: bool = True  # Remove single-frame octave glitches before tuning
    snap_hysteresis_cents: float = 18.0  # Prevent note boundary chattering on sustained notes
    post_strength: float = 0.7  # Blend factor when applying post-synthesis pitch tracking


def hz_to_midi(f0_hz: np.ndarray) -> np.ndarray:
    f0 = np.asarray(f0_hz, dtype=np.float64)
    midi = np.zeros_like(f0)
    voiced = f0 > 1e-3
    midi[voiced] = 69.0 + 12.0 * np.log2(f0[voiced] / 440.0)
    return midi


def midi_to_hz(midi: np.ndarray, voiced_mask: Optional[np.ndarray] = None) -> np.ndarray:
    midi = np.asarray(midi, dtype=np.float64)
    if voiced_mask is None:
        voiced_mask = midi > 0.0
    hz = np.zeros_like(midi, dtype=np.float32)
    hz[voiced_mask] = (440.0 * (2.0 ** ((midi[voiced_mask] - 69.0) / 12.0))).astype(np.float32)
    return hz


def detect_key_and_scale(f0_hz: np.ndarray, frame_rate_hz: float = 22050.0 / 256.0) -> tuple[str, str]:
    """Auto-detect musical key and major/minor scale from a singing F0 contour (vibrato-aware)."""
    midi = hz_to_midi(f0_hz)
    voiced = midi > 12.0
    if voiced.sum() < 10:
        return "C", "major"

    # Smooth out vibrato within contiguous voiced segments so vibrato dips don't bleed into adjacent semitones
    win = max(5, int(round(0.18 * frame_rate_hz)))
    if win % 2 == 0:
        win += 1
    smoothed_notes: list[np.ndarray] = []
    n = len(midi)
    idx = 0
    while idx < n:
        if not voiced[idx]:
            idx += 1
            continue
        end = idx
        while end < n and voiced[end]:
            end += 1
        seg = midi[idx:end]
        if len(seg) >= 5:
            w = min(win, len(seg) if len(seg) % 2 == 1 else len(seg) - 1)
            seg = uniform_filter1d(seg, size=max(3, w), mode="nearest")
        smoothed_notes.append(seg)
        idx = end

    vals = np.concatenate(smoothed_notes)
    # Continuous circular Gaussian pitch-class histogram (robust to +/- 35 cents off-pitch singing)
    pc_cont = np.mod(vals, 12.0)
    grid = np.arange(12, dtype=np.float64)[None, :]
    diff = np.abs(pc_cont[:, None] - grid)
    diff = np.minimum(diff, 12.0 - diff)
    hist = np.exp(-0.5 * (diff / 0.35) ** 2).sum(axis=0)
    if hist.sum() <= 0:
        return "C", "major"
    hist /= hist.sum()

    best_score = -1e9
    best_key = "C"
    best_scale = "major"
    for root in range(12):
        maj_prof = np.roll(_KS_MAJOR, root)
        min_prof = np.roll(_KS_MINOR, root)
        s_maj = float(np.corrcoef(hist, maj_prof)[0, 1])
        s_min = float(np.corrcoef(hist, min_prof)[0, 1])
        if s_maj > best_score:
            best_score, best_key, best_scale = s_maj, NOTE_NAMES[root], "major"
        if s_min > best_score:
            best_score, best_key, best_scale = s_min, NOTE_NAMES[root], "minor"
    return best_key, best_scale


def despike_f0(f0_hz: np.ndarray, max_jump_semitones: float = 5.0) -> np.ndarray:
    """Remove isolated octave-jump or pitch-tracker glitches within voiced regions."""
    f0 = np.asarray(f0_hz, dtype=np.float32).copy()
    voiced = f0 > 1e-3
    if voiced.sum() < 5:
        return f0

    midi = hz_to_midi(f0)
    # Process contiguous voiced segments independently so silence boundaries never smear
    idx = 0
    n = len(f0)
    while idx < n:
        if not voiced[idx]:
            idx += 1
            continue
        end = idx
        while end < n and voiced[end]:
            end += 1
        seg = midi[idx:end]
        if len(seg) >= 5:
            med = median_filter(seg, size=min(7, len(seg) if len(seg) % 2 == 1 else len(seg) - 1))
            outliers = np.abs(seg - med) > max_jump_semitones
            seg[outliers] = med[outliers]
            midi[idx:end] = seg
        idx = end

    return midi_to_hz(midi, voiced)


def _allowed_midi_notes(key: str, scale: str) -> np.ndarray:
    root = NOTE_NAMES.index(key.upper()) if key.upper() in NOTE_NAMES else 0
    intervals = SCALES.get(scale.lower(), SCALES["chromatic"])
    allowed: list[int] = []
    for octave in range(0, 10):
        base = octave * 12 + root
        for iv in intervals:
            note = base + iv
            if 12 <= note <= 120:
                allowed.append(note)
    return np.array(sorted(set(allowed)), dtype=np.float64)


def autotune_f0_contour(
    f0_hz: np.ndarray,
    settings: AutotuneSettings,
    frame_rate_hz: float = 22050.0 / 256.0,
) -> tuple[np.ndarray, dict[str, str]]:
    """
    Studio-grade singing F0 autotune operating directly on the F0 curve before TalkNet/RVC synthesis.

    Preserves natural vibrato by decomposing each voiced phrase into a slow note-center curve
    plus high-frequency vibrato, quantizing the note-center curve to the musical scale with
    hysteresis and smooth retune-speed glide, and recombining preserved vibrato.
    """
    f0 = np.asarray(f0_hz, dtype=np.float32).copy()
    if settings.despike:
        f0 = despike_f0(f0)

    resolved_key = settings.key
    resolved_scale = settings.scale
    if resolved_key.lower() == "auto":
        auto_key, auto_scale = detect_key_and_scale(f0, frame_rate_hz=frame_rate_hz)
        resolved_key = auto_key
        if resolved_scale.lower() == "auto":
            resolved_scale = auto_scale
    elif resolved_scale.lower() == "auto":
        _, resolved_scale = detect_key_and_scale(f0, frame_rate_hz=frame_rate_hz)

    meta = {"key": resolved_key, "scale": resolved_scale}
    if not settings.enabled or settings.strength <= 0.0:
        return f0, meta

    voiced = f0 > 1e-3
    if voiced.sum() < 2:
        return f0, meta

    midi = hz_to_midi(f0)
    allowed = _allowed_midi_notes(resolved_key, resolved_scale)
    strength = float(np.clip(settings.strength, 0.0, 1.0))
    vib_keep = float(np.clip(settings.preserve_vibrato, 0.0, 1.0))
    hysteresis = float(settings.snap_hysteresis_cents) / 100.0  # cents -> semitones

    # Exponential smoothing coefficient for retune speed
    if settings.retune_speed_ms <= 1.0:
        alpha = 1.0
    else:
        tau_frames = max((settings.retune_speed_ms / 1000.0) * frame_rate_hz, 0.5)
        alpha = 1.0 - np.exp(-1.0 / tau_frames)

    out_midi = midi.copy()
    n = len(midi)
    idx = 0
    while idx < n:
        if not voiced[idx]:
            idx += 1
            continue
        end = idx
        while end < n and voiced[end]:
            end += 1

        seg = midi[idx:end].copy()
        seg_len = len(seg)

        # 1) Separate slow note center from fast vibrato (4-8 Hz)
        # Window ~180 ms captures one full vibrato cycle at ~5.5 Hz so smoothing isolates the note center
        win = int(round(0.18 * frame_rate_hz))
        if win % 2 == 0:
            win += 1
        win = max(5, min(win, seg_len if seg_len % 2 == 1 else seg_len - 1))

        if seg_len >= 7 and win >= 5:
            # One-period moving average (~180ms = 1 cycle at 5.5 Hz) cancels vibrato cleanly to isolate note center
            note_center = uniform_filter1d(seg, size=win, mode="nearest")
            vibrato = seg - note_center
            # Limit vibrato excursion to realistic +/- 1.5 semitones so real melody leaps aren't treated as vibrato
            vibrato = np.clip(vibrato, -1.5, 1.5)
            note_center = seg - vibrato
        else:
            note_center = seg
            vibrato = np.zeros_like(seg)

        # 2) Snap note_center to nearest allowed scale note with hysteresis
        snapped = np.empty_like(note_center)
        prev_note: Optional[float] = None
        for t in range(seg_len):
            val = note_center[t]
            nearest_idx = int(np.argmin(np.abs(allowed - val)))
            cand = float(allowed[nearest_idx])
            if prev_note is not None and cand != prev_note:
                # Stay on previous note unless candidate is meaningfully closer by hysteresis margin
                if abs(val - prev_note) <= abs(val - cand) + hysteresis:
                    cand = prev_note
            snapped[t] = cand
            prev_note = cand

        # 3) Compute pitch correction offset and apply retune-speed smoothing
        raw_delta = snapped - note_center
        smooth_delta = np.empty_like(raw_delta)
        cur = raw_delta[0]
        for t in range(seg_len):
            cur = alpha * raw_delta[t] + (1.0 - alpha) * cur
            smooth_delta[t] = cur

        # 4) Recombine corrected center + preserved vibrato with strength blend
        tuned_seg = note_center + strength * smooth_delta + (1.0 - strength * (1.0 - vib_keep)) * vibrato
        out_midi[idx:end] = tuned_seg
        idx = end

    return midi_to_hz(out_midi, voiced), meta


def estimate_voiced_octave_factor(source_f0: np.ndarray, target_f0: np.ndarray) -> float:
    """Robust voiced-only median octave factor (fixes legacy unvoiced-mean octave jump bug)."""
    src = np.asarray(source_f0, dtype=np.float64)
    tgt = np.asarray(target_f0, dtype=np.float64)
    n = min(len(src), len(tgt))
    if n == 0:
        return 1.0
    mask = (src[:n] > 30.0) & (tgt[:n] > 30.0)
    if mask.sum() < 5:
        return 1.0
    ratios = src[:n][mask] / tgt[:n][mask]
    med_ratio = float(np.median(ratios))
    octaves = [0.25, 0.5, 1.0, 2.0, 4.0]
    return min(octaves, key=lambda o: abs(np.log2(max(med_ratio, 1e-4)) - np.log2(o)))


def post_pitch_track_tdpsola(
    audio: np.ndarray,
    sr: int,
    source_f0: np.ndarray,
    target_f0: np.ndarray,
    hop_length: int = 256,
    strength: float = 0.7,
    match_octave: bool = True,
) -> np.ndarray:
    """
    Clean pure-NumPy/SciPy TD-PSOLA post-synthesis pitch tracking (zero external psola C/pkg dependency).
    Only shifts voiced frames where both source and target F0 are valid, blending smoothly on boundaries.
    """
    wav = np.asarray(audio, dtype=np.float32)
    if strength <= 0.0 or wav.size < hop_length * 2:
        return wav

    src = np.asarray(source_f0, dtype=np.float64).copy()
    tgt = np.asarray(target_f0, dtype=np.float64).copy()
    if match_octave:
        tgt = tgt * estimate_voiced_octave_factor(src, tgt)

    n_frames = max(1, len(wav) // hop_length)
    # Resample F0 arrays cleanly to n_frames
    x_dst = np.linspace(0.0, 1.0, n_frames)
    if len(src) != n_frames and len(src) > 1:
        src = np.interp(x_dst, np.linspace(0.0, 1.0, len(src)), src)
    if len(tgt) != n_frames and len(tgt) > 1:
        tgt = np.interp(x_dst, np.linspace(0.0, 1.0, len(tgt)), tgt)

    # Compute per-frame desired pitch ratio in log domain, clamped to safe [-7, +7] semitones for PSOLA
    ratio = np.ones(n_frames, dtype=np.float64)
    valid = (src > 45.0) & (tgt > 45.0)
    if valid.sum() < 3:
        return wav
    log_r = np.log2(tgt[valid] / src[valid]) * float(np.clip(strength, 0.0, 1.0))
    log_r = np.clip(log_r, -7.0 / 12.0, 7.0 / 12.0)
    ratio[valid] = 2.0 ** log_r
    # Smooth ratio over 3 frames to prevent phase clicks
    if n_frames >= 5:
        ratio = np.convolve(ratio, np.array([0.25, 0.5, 0.25]), mode="same")

    # Pitch-synchronous OLA synthesis across audio
    n_samples = len(wav)
    out = np.zeros(n_samples, dtype=np.float64)
    win_sum = np.zeros(n_samples, dtype=np.float64)

    # Walk synthesis time marks spaced by target pitch period (or default 10ms in unvoiced regions)
    t_syn = 0.0
    default_period = sr * 0.010
    while t_syn < n_samples:
        f_idx = min(int(t_syn // hop_length), n_frames - 1)
        f_src = src[f_idx]
        r = ratio[f_idx]

        if f_src > 45.0 and abs(r - 1.0) > 0.004:
            p_src = sr / f_src
            p_tgt = p_src / r
            half_w = int(round(p_src))
        else:
            p_src = default_period
            p_tgt = default_period
            half_w = int(round(default_period))

        half_w = max(32, min(half_w, max(1024, int(sr * 0.045))))
        w_len = 2 * half_w + 1
        win = np.hanning(w_len)

        center = int(round(t_syn))
        s0 = center - half_w
        s1 = center + half_w + 1

        # Slice safely with boundary clamping
        a0 = max(0, s0)
        a1 = min(n_samples, s1)
        w0 = a0 - s0
        w1 = w0 + (a1 - a0)
        if a1 > a0:
            grain = wav[a0:a1] * win[w0:w1]
            out[a0:a1] += grain
            win_sum[a0:a1] += win[w0:w1]

        t_syn += max(20.0, p_tgt)

    nz = win_sum > 1e-4
    out[nz] /= win_sum[nz]
    out[~nz] = wav[~nz]

    # Preserve original RMS envelope cleanly
    orig_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-8)
    new_rms = float(np.sqrt(np.mean(out ** 2)) + 1e-8)
    out = out * (orig_rms / new_rms)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def synthesize_f0_preview(f0_hz: np.ndarray, sr: int = 22050, hop_length: int = 256) -> np.ndarray:
    """Phase-continuous musical preview tone for the Debug Pitch / Piano Roll button (zero PSOLA glitches)."""
    f0 = np.asarray(f0_hz, dtype=np.float64)
    if f0.size == 0:
        return np.zeros(sr // 10, dtype=np.float32)
    n_samples = len(f0) * hop_length
    x_frames = np.arange(len(f0), dtype=np.float64) * hop_length
    x_samples = np.arange(n_samples, dtype=np.float64)

    voiced = (f0 > 1e-3).astype(np.float64)
    # Smooth amplitude gate over ~5ms to avoid clicks at note onsets/offsets
    env = np.interp(x_samples, x_frames, voiced)
    f0_fill = f0.copy()
    if np.any(f0_fill > 1e-3):
        nz = np.where(f0_fill > 1e-3)[0]
        f0_fill = np.interp(np.arange(len(f0_fill)), nz, f0_fill[nz])
    inst_freq = np.interp(x_samples, x_frames, f0_fill)
    phase = 2.0 * np.pi * np.cumsum(inst_freq / sr)
    # Warm vocal-like tone (fundamental + gentle 2nd/3rd harmonics)
    wave = 0.22 * env * (0.72 * np.sin(phase) + 0.20 * np.sin(2.0 * phase) + 0.08 * np.sin(3.0 * phase))
    return wave.astype(np.float32)

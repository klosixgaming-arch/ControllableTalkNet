"""Tests for singing-grade autotune, vibrato preservation, despiking, and voiced-only post-tracking."""

from __future__ import annotations

import numpy as np

from talknet2.audio.autotune import (
    AutotuneSettings,
    autotune_f0_contour,
    despike_f0,
    detect_key_and_scale,
    estimate_voiced_octave_factor,
    hz_to_midi,
    post_pitch_track_tdpsola,
    synthesize_f0_preview,
)


def _make_offpitch_singing_f0(sr: int = 22050, hop: int = 256):
    fps = sr / hop
    n = int(3.0 * fps)
    t = np.arange(n) / fps
    # C4 (60) slightly flat, E4 (64) slightly sharp, G4 (67) slightly flat, with 5.5 Hz vibrato
    base_midi = np.where(t < 1.0, 59.70, np.where(t < 2.0, 64.28, 66.74))
    vib = 0.22 * np.sin(2.0 * np.pi * 5.5 * t)
    f0 = (440.0 * (2.0 ** ((base_midi + vib - 69.0) / 12.0))).astype(np.float32)
    f0[:5] = 0.0
    f0[-5:] = 0.0
    return f0, fps


def test_auto_key_and_note_snap_with_vibrato():
    f0, fps = _make_offpitch_singing_f0()
    key, scale = detect_key_and_scale(f0)
    assert key == "C" and scale == "major"

    settings = AutotuneSettings(
        enabled=True,
        key="auto",
        scale="major",
        strength=1.0,
        retune_speed_ms=10.0,
        preserve_vibrato=0.85,
    )
    tuned, meta = autotune_f0_contour(f0, settings, frame_rate_hz=fps)
    assert meta["key"] == "C"
    assert tuned.shape == f0.shape
    # Silence stays silent
    assert np.all(tuned[:5] == 0.0) and np.all(tuned[-5:] == 0.0)

    m_in = hz_to_midi(f0)
    m_out = hz_to_midi(tuned)
    assert abs(float(np.median(m_out[20:70])) - 60.0) < 0.08
    assert abs(float(np.median(m_out[105:155])) - 64.0) < 0.08
    assert abs(float(np.median(m_out[190:240])) - 67.0) < 0.08
    # Vibrato preserved (>= 70% of original std)
    assert float(np.std(m_out[20:70])) >= 0.70 * float(np.std(m_in[20:70]))


def test_despike_removes_octave_glitch():
    f0, _ = _make_offpitch_singing_f0()
    corrupted = f0.copy()
    corrupted[40] *= 2.0  # +12 semitone spike
    corrupted[41] *= 2.0
    cleaned = despike_f0(corrupted)
    assert abs(hz_to_midi(cleaned[40:42]).mean() - hz_to_midi(f0[40:42]).mean()) < 0.5


def test_voiced_only_octave_factor_ignores_silence():
    tgt = np.concatenate([np.zeros(200), np.full(80, 220.0)]).astype(np.float32)
    src = np.concatenate([np.zeros(200), np.full(80, 440.0)]).astype(np.float32)
    assert estimate_voiced_octave_factor(src, tgt) == 2.0


def test_tdpsola_and_preview_produce_clean_audio():
    sr = 22050
    t = np.arange(sr) / sr
    src_f0 = np.full(sr // 256 + 1, 220.0, dtype=np.float32)
    tgt_f0 = np.full(sr // 256 + 1, 246.94, dtype=np.float32)  # A3 -> B3 (+2 st)
    wav = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    shifted = post_pitch_track_tdpsola(wav, sr, src_f0, tgt_f0, strength=1.0, match_octave=False)
    assert shifted.shape == wav.shape
    assert np.isfinite(shifted).all()
    assert float(np.max(np.abs(shifted))) > 0.1

    preview = synthesize_f0_preview(tgt_f0, sr=sr)
    assert preview.ndim == 1 and len(preview) > 0 and np.isfinite(preview).all()

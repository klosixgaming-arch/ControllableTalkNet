"""Tests for AY/EY -> 'ee' fixes, foolproof 48 kHz auto-training, and system light/dark theme UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from server import app as server_module
from talknet2.audio.io import resample_audio
from talknet2.config import AppConfig
from talknet2.model_manager import ModelManager
from talknet2.models.aligner import stabilize_sustained_diphthongs
from talknet2.models.talknet import TalkNetSpect, load_talknet_nemo
from talknet2.models.vocab import ArpabetTextParser
from talknet2.pipeline import ControllableTalkNet2, SynthesisRequest
from talknet2.training.dataset_prep import DatasetProject
from talknet2.training.talknet_trainer import TalkNetTrainConfig, auto_prepare_and_train

LEGACY_MODELS_DIR = Path(r"A:\TalkNetOffline\ControllableTalkNet\models")
LEGACY_VOICE_ID = "1hGy7OUibrYrmkww8zC5G3TIUD_LfLOya"


def test_ay_ey_g2p_and_stretched_lyrics_fix():
    """Verify CMUdict -ay -> IY words and stretched singing words never emit spurious IY."""
    parser = ArpabetTextParser(Path(__file__).resolve().parent.parent / "horsewords.clean")

    # Days of week & "-day" words must use EY (long A), never ending in IY
    for word in ("Monday", "Tuesday", "Wednesday", "Friday", "Saturday"):
        _, arpa = parser.encode(word)
        assert arpa.endswith("D EY}"), f"{word} decoded unexpectedly as {arpa}"

    # Stretched lyrics & vocal runs must normalize back to the real base word (zero trailing IY)
    stretched_cases = {
        "sayyy": "S EY",
        "staaay": "S T EY",
        "heyyy": "HH EY",
        "playyy": "P L EY",
        "okayy": "OW K EY",
        "todayy": "T AH D EY",
        "myyy": "M AY",
        "ayyy": "EY",
        "feeeel": "F IY L",
    }
    for word, expected_core in stretched_cases.items():
        _, arpa = parser.encode(word)
        assert expected_core in arpa, f"{word} decoded as {arpa}, expected {expected_core}"
        if word != "feeeel":
            assert "IY" not in arpa, f"{word} emitted spurious IY: {arpa}"

    # Stretched words matching known words should not be flagged OOV
    assert parser.find_oov_words("Sayyy staaay playyy myyy") == []


def test_sustained_diphthong_stabilizer():
    """Verify sustained EY/AY diphthongs split into open nucleus + off-glide with exact duration sum."""
    parser = ArpabetTextParser(Path(__file__).resolve().parent.parent / "horsewords.clean")
    labels = parser.vocab.labels
    toks, _ = parser.encode("stay")  # ['S', 'T', 'EY']
    assert [labels[t] for t in toks] == ["S", "T", "EY"]

    # Short normal speech (0.15s = 15 frames @ 100 fps) stays untouched
    durs_short = np.array([4, 2, 1, 2, 1, 1, 14], dtype=np.int64)
    out_toks_s, out_durs_s = stabilize_sustained_diphthongs(toks, durs_short, labels, frame_rate_hz=100.0)
    assert out_toks_s == toks
    assert np.array_equal(out_durs_s, durs_short)

    # Sustained singing note (0.80s = 80 frames @ 100 fps) anchors EH before EY and preserves exact sum
    durs_long = np.array([4, 2, 1, 2, 1, 1, 79], dtype=np.int64)
    out_toks_l, out_durs_l = stabilize_sustained_diphthongs(toks, durs_long, labels, frame_rate_hz=100.0)
    assert [labels[t] for t in out_toks_l] == ["S", "T", "EH", "EY"]
    assert int(out_durs_l.sum()) == int(durs_long.sum())
    assert len(out_durs_l) == 2 * len(out_toks_l) + 1

    # Also test AY ("fly") -> AA + AY
    toks_ay, _ = parser.encode("fly")
    durs_ay = np.array([3, 2, 0, 2, 0, 1, 69], dtype=np.int64)
    out_toks_ay, out_durs_ay = stabilize_sustained_diphthongs(toks_ay, durs_ay, labels, frame_rate_hz=100.0)
    assert [labels[t] for t in out_toks_ay] == ["F", "L", "AA", "AY"]
    assert int(out_durs_ay.sum()) == int(durs_ay.sum())

    if (LEGACY_MODELS_DIR / LEGACY_VOICE_ID).exists():
        spect = load_talknet_nemo(LEGACY_MODELS_DIR / LEGACY_VOICE_ID / "TalkNetSpect.nemo", "cpu")
        assert isinstance(spect, TalkNetSpect)
        t_t = torch.tensor(out_toks_ay, dtype=torch.long).unsqueeze(0)
        d_t = torch.from_numpy(out_durs_ay).long().unsqueeze(0)
        f0_t = torch.full((1, int(out_durs_ay.sum())), 240.0, dtype=torch.float32)
        with torch.inference_mode():
            mel = spect.force_spectrogram(t_t, d_t, f0_t)
        assert mel.shape[1] == 80 and mel.shape[2] == int(out_durs_ay.sum()) and torch.isfinite(mel).all()


def test_foolproof_dataset_prep_and_auto_clean(tmp_path: Path):
    """Verify corrupt file skip, DC/rumble cleanup, adaptive VAD fallback, auto-clean, and readiness stats."""
    proj = DatasetProject(tmp_path, "FoolproofProj")

    # 1) Save a corrupt non-audio file + a short valid 1.2s harmonic tone wav
    proj.save_raw_file("corrupt_not_audio.wav", b"not a valid riff wav")
    t = np.arange(int(48000 * 1.2), dtype=np.float32) / 48000.0
    # Add DC offset + gentle 220 Hz vocal-like waveform
    wav = (0.08 + 0.35 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(str(proj.raw_dir / "valid_short.wav"), wav, 48000, subtype="PCM_16")

    clips = proj.slice_all_raw(min_sec=1.5, max_sec=9.5, silence_db=-38.0)
    assert len(clips) >= 1
    out_48, sr48 = sf.read(str(proj.wavs_48k / clips[0].filename))
    assert sr48 == 48000
    assert abs(float(np.mean(out_48))) < 0.01  # DC offset removed!

    # Assign 1 good clip + 1 hallucination clip and test auto_clean_clips
    clips[0].text = "Clean training sentence."
    clips[0].align_score = -0.8
    bad_clip = clips[0]
    from talknet2.training.dataset_prep import DatasetClip

    clips.append(
        DatasetClip(
            id="clip_9999",
            filename=bad_clip.filename,
            duration_sec=1.2,
            text="Thank you for watching.",
            flags=["hallucination"],
            enabled=True,
        )
    )
    proj.save_clips(clips)
    clean_res = proj.auto_clean_clips()
    assert clean_res["disabled_count"] == 1
    reloaded = proj.load_clips()
    assert reloaded[0].enabled is True and reloaded[1].enabled is False

    stats = proj.get_stats(device_mem_gb=64.0, is_shared_mem=True)
    assert stats["has_raw"] is True
    assert stats["has_clips"] is True
    assert stats["recommended_batch_size"] <= 8  # Shared-memory laptop safe cap!
    assert "quality_tier" in stats and "ready_for_rvc" in stats


@pytest.mark.skipif(not (LEGACY_MODELS_DIR / LEGACY_VOICE_ID).exists(), reason="Legacy models not present")
def test_one_click_auto_train_48k_and_theme_ui(tmp_path: Path):
    """Verify 1-click auto_prepare_and_train from raw 48 kHz wav AND system light/dark theme + UI controls."""
    cfg = AppConfig.load()
    cfg.models_dir = str(tmp_path / "models")
    cfg.rvc_models_dir = str(tmp_path / "models" / "rvc")
    cfg.training_dir = str(tmp_path / "training_runs")
    cfg.outputs_dir = str(tmp_path / "outputs")
    cfg.reference_dir = str(tmp_path / "refs")
    cfg.ensure_dirs()

    eng = ControllableTalkNet2(cfg)
    server_module._engine = eng
    client = TestClient(server_module.app)

    # Verify HTML & CSS expose System light/dark mode + 1-click Auto-Train + AY/EY fix toggle
    html = client.get("/").text
    assert "theme-select" in html and "ctn2_theme" in html
    assert "btn-train-auto" in html and "chk-fix-ay" in html and "48 kHz (Default)" in html
    css = client.get("/static/styles.css").text
    assert "prefers-color-scheme: light" in css and ':root[data-theme="light"]' in css

    # Verify auto-clean endpoint responds cleanly
    res_init = eng.generate(
        SynthesisRequest(
            voice_id=LEGACY_VOICE_ID,
            transcript="Testing automatic forty eight kilohertz voice preparation.",
            disable_reference=True,
        ),
        save_history=False,
    )
    assert res_init.sample_rate == 48000

    # Put ONLY raw audio into project (no pre-slicing, no transcripts!) and run auto_prepare_and_train in 48 kHz RVC/TalkNet
    proj = DatasetProject(Path(cfg.training_dir), "AutoTrain48k")
    sf.write(str(proj.raw_dir / "raw_48k.wav"), resample_audio(res_init.audio, res_init.sample_rate, 48000), 48000)

    out = auto_prepare_and_train(
        project=proj,
        voice_name="AutoTrain48k",
        output_models_dir=Path(cfg.models_dir),
        model_manager=ModelManager(cfg),
        parser=eng.parser,
        device=eng.device,
        cache_dir=Path(cfg.cache_dir),
        train_cfg=TalkNetTrainConfig(
            mode="talknet_only",
            preset="custom",
            talknet_sample_rate=48000,
            durs_epochs=1,
            pitch_epochs=1,
            spect_epochs=1,
            batch_size=0,  # verify hardware-auto batch size resolution
            warmstart_voice_id=LEGACY_VOICE_ID,
        ),
        whisper_getter=eng.get_whisper,
    )
    assert out["sample_rate"] == 48000
    assert (Path(out["output_dir"]) / "TalkNetSpect.nemo").exists()
    # Verify auto_prepare_and_train automatically sliced AND transcribed!
    clips = proj.load_clips()
    assert len(clips) >= 1 and any(c.text.strip() for c in clips)

    # Test auto-clean API route cleanly
    r_clean = client.post("/api/train/projects/AutoTrain48k/auto-clean")
    assert r_clean.status_code == 200 and "stats" in r_clean.json()

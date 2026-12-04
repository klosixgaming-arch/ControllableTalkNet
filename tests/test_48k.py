"""End-to-end tests for Native 48 kHz TalkNet/TalkNetSinger (BigVGAN-48k, 256-mel, 100 fps) & NovaSR."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from talknet2.audio.autotune import AutotuneSettings
from talknet2.audio.io import resample_audio
from talknet2.config import AppConfig
from talknet2.device import select_device
from talknet2.models.aligner import rescale_durations
from talknet2.models.bigvgan import BigVGAN48kVocoder, bigvgan_mel_spectrogram
from talknet2.models.features import AudioToMelSpectrogramPreprocessor
from talknet2.models.novasr import NovaSRUpsampler
from talknet2.pipeline import ControllableTalkNet2, SynthesisRequest
from talknet2.rvc.inference import RVCSettings
from talknet2.training.dataset_prep import DatasetProject
from talknet2.training.talknet_trainer import (
    TalkNetTrainConfig,
    _default_spect_cfg,
    train_voice_pipeline,
)
from talknet2.model_manager import ModelManager
from talknet2.models.vocab import ArpabetTextParser

LEGACY_MODELS_DIR = Path(r"A:\TalkNetOffline\ControllableTalkNet\models")
LEGACY_VOICE_ID = "1hGy7OUibrYrmkww8zC5G3TIUD_LfLOya"
SB2025_RVC = Path(__file__).resolve().parent.parent / "models" / "rvc" / "SB2025.pth"


def test_rescale_durations():
    """Verify cumulative duration rescaling preserves exact frame count and active states."""
    # Upscale 86.13 fps -> 100.0 fps
    durs_22k = np.array([4, 10, 0, 8, 12, 2, 15, 5], dtype=np.int64)
    out = rescale_durations(durs_22k, target_total_frames=65)
    assert out.shape == durs_22k.shape
    assert int(out.sum()) == 65
    assert np.all(out[durs_22k > 0] >= 1)

    # Collapse prevention when 1-frame active phoneme shrinks under downscale
    durs_edge = np.array([20, 1, 20, 1, 20], dtype=np.int64)
    out_dn = rescale_durations(durs_edge, target_total_frames=30)
    assert int(out_dn.sum()) == 30
    assert np.all(out_dn[durs_edge > 0] >= 1)

    # Identity & zero handling
    assert np.array_equal(rescale_durations(durs_22k, int(durs_22k.sum())), durs_22k)
    assert int(rescale_durations(durs_22k, 0).sum()) == 0


def test_bigvgan_48k_strict_load_and_roundtrip(tmp_path: Path):
    """Verify pure-PyTorch BigVGAN-48k loads strict=True, matches 48k preprocessor mel, and vocodes cleanly."""
    cfg = AppConfig.load()
    dev = select_device(cfg.device)

    # Cold load from checkpoint -> builds .safetensors cache; warm load verifies cache round-trip
    voc = BigVGAN48kVocoder(device=dev, cache_dir=cfg.cache_dir)
    voc_cached = BigVGAN48kVocoder(device=dev, cache_dir=cfg.cache_dir)
    assert voc.sample_rate == 48000 and voc.hop_size == 480 and voc.num_mels == 256
    assert (Path(cfg.cache_dir) / "nemo_cache" / "bigvgan_48k_wnremoved.safetensors").exists()

    # Generate 1.5s rich harmonic singing waveform at 48 kHz
    sr = 48000
    n_samples = int(sr * 1.5)
    t = torch.arange(n_samples, dtype=torch.float32) / sr
    f0 = 220.0 + 5.0 * torch.sin(2.0 * np.pi * 5.5 * t)
    phase = 2.0 * np.pi * torch.cumsum(f0 / sr, dim=0)
    wav = sum((0.3 / k) * torch.sin(k * phase) for k in range(1, 35))
    wav = (wav / wav.abs().max() * 0.7).unsqueeze(0).to(dev)

    mel_bvg = bigvgan_mel_spectrogram(wav)
    prep_cfg = {k: v for k, v in _default_spect_cfg(sample_rate=48000)["preprocessor"].items() if k != "_target_"}
    prep = AudioToMelSpectrogramPreprocessor(**prep_cfg).to(dev)
    with torch.no_grad():
        mel_prep, mel_len = prep(wav, torch.tensor([n_samples], device=dev))

    assert mel_bvg.shape == (1, 256, 150)
    assert mel_prep.shape == (1, 256, 150)
    assert int(mel_len.item()) == 150
    mean_diff = float((mel_bvg - mel_prep).abs().mean().item())
    max_diff = float((mel_bvg - mel_prep).abs().max().item())
    assert mean_diff < 1e-4, f"48 kHz preprocessor mean diff from BigVGAN mel: {mean_diff}"
    assert max_diff < 1e-2, f"48 kHz preprocessor max diff from BigVGAN mel: {max_diff}"

    # Verify exact CPU bit-equivalence (no batched-vs-2D GPU FMA rounding at -11.5 floor)
    mel_bvg_cpu = bigvgan_mel_spectrogram(wav.cpu())
    with torch.no_grad():
        mel_prep_cpu, _ = prep.cpu()(wav.cpu(), torch.tensor([n_samples]))
    assert float((mel_bvg_cpu - mel_prep_cpu).abs().max().item()) < 1e-5
    prep.to(dev)

    audio_out, out_sr = voc_cached.vocode(mel_bvg)
    assert out_sr == 48000
    assert len(audio_out) == 150 * 480
    assert np.isfinite(audio_out).all()
    assert 0.05 < float(np.sqrt(np.mean(audio_out**2))) < 1.0

    # Check reconstructed mel fidelity
    mel_rec = bigvgan_mel_spectrogram(torch.from_numpy(audio_out).unsqueeze(0).to(dev))
    assert float((mel_bvg - mel_rec[..., :150]).abs().mean().item()) < 1.5


def test_novasr_48k_superres(tmp_path: Path):
    """Verify NovaSR upsamples to 48,000 Hz cleanly standalone and inside ControllableTalkNet2."""
    cfg = AppConfig.load()
    dev = select_device(cfg.device)
    upsampler = NovaSRUpsampler(device=dev, cache_dir=cfg.cache_dir)

    t = np.arange(int(22050 * 1.0), dtype=np.float32) / 22050.0
    wav_22k = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) + 0.1 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    out, out_sr = upsampler.superres(wav_22k, 22050)
    assert out_sr == 48000
    assert abs(len(out) - 48000) <= 64
    assert np.isfinite(out).all() and np.max(np.abs(out)) <= 1.0

    if (LEGACY_MODELS_DIR / LEGACY_VOICE_ID).exists():
        cfg.outputs_dir = str(tmp_path / "outputs")
        cfg.ensure_dirs()
        eng = ControllableTalkNet2(cfg)
        res = eng.generate(
            SynthesisRequest(
                voice_id=LEGACY_VOICE_ID,
                transcript="Testing forty eight kilohertz super resolution with Nova SR.",
                disable_reference=True,
                superres_mode="novasr",
            ),
            save_history=False,
        )
        assert res.native_sample_rate == 22050
        assert res.sample_rate == 48000
        assert len(res.audio) > 40000 and np.isfinite(res.audio).all()


@pytest.mark.skipif(not (LEGACY_MODELS_DIR / LEGACY_VOICE_ID).exists(), reason="Legacy models not present")
def test_native_48k_talknet_train_and_inference(tmp_path: Path):
    """End-to-end 1-epoch Native 48 kHz TalkNetSinger training (warm-started from 22k voice) + DRA & Ref synthesis."""
    cfg = AppConfig.load()
    cfg.models_dir = str(tmp_path / "models")
    cfg.rvc_models_dir = str(tmp_path / "models" / "rvc")
    cfg.training_dir = str(tmp_path / "training_runs")
    cfg.outputs_dir = str(tmp_path / "outputs")
    cfg.reference_dir = str(tmp_path / "refs")
    cfg.ensure_dirs()

    eng = ControllableTalkNet2(cfg)
    lines = [
        "Hello world, native forty eight kilohertz singing voice.",
        "Controllable TalkNet two renders full studio clarity.",
    ]
    parts = []
    for line in lines:
        res = eng.generate(
            SynthesisRequest(voice_id=LEGACY_VOICE_ID, transcript=line, disable_reference=True, superres_mode="novasr"),
            save_history=False,
        )
        parts.append(resample_audio(res.audio, res.sample_rate, 48000))
        parts.append(np.zeros(int(0.6 * 48000), dtype=np.float32))
    raw_wav = np.concatenate(parts)

    proj = DatasetProject(Path(cfg.training_dir), "TestVoice48k")
    raw_path = proj.raw_dir / "source_48k.wav"
    sf.write(str(raw_path), raw_wav, 48000, subtype="PCM_16")

    clips = proj.slice_all_raw(min_sec=1.0, max_sec=9.5, silence_db=-35.0)
    assert len(clips) >= 2
    for i, c in enumerate(clips):
        c.text = lines[i % len(lines)]
        c.enabled = True
    proj.save_clips(clips)

    mm = ModelManager(cfg)
    parser = ArpabetTextParser(cfg.horsewords_path)
    out = train_voice_pipeline(
        project=proj,
        voice_name="TestVoice48k",
        output_models_dir=Path(cfg.models_dir),
        model_manager=mm,
        parser=parser,
        device=eng.device,
        cache_dir=Path(cfg.cache_dir),
        train_cfg=TalkNetTrainConfig(
            mode="singer_only",
            preset="custom",
            talknet_sample_rate=48000,
            durs_epochs=1,
            pitch_epochs=1,
            spect_epochs=1,
            batch_size=2,
            warmstart_voice_id=LEGACY_VOICE_ID,
        ),
    )

    assert out["sample_rate"] == 48000
    out_dir = Path(out["output_dir"])
    assert (out_dir / "TalkNetDurs.nemo").exists()
    assert (out_dir / "TalkNetPitch.nemo").exists()
    assert (out_dir / "TalkNetSinger.nemo").exists()
    assert not (out_dir / "hifiganmodel").exists()

    # Reload into a fresh engine and confirm 48 kHz auto-detection + BigVGAN-48k routing
    eng2 = ControllableTalkNet2(cfg)
    voices = eng2.models.list_voices()
    v48 = next((v for v in voices if v.id == proj.slug), None)
    assert v48 is not None
    assert v48.sample_rate == 48000
    assert v48.vocoder_type == "bigvgan_48k"
    assert v48.is_singing is True

    # 1) DRA (text-only) synthesis at native 48,000 Hz
    res_dra = eng2.generate(
        SynthesisRequest(
            voice_id=v48.id,
            transcript="Testing native forty eight kilohertz synthesis without reference.",
            disable_reference=True,
        ),
        save_history=False,
    )
    assert res_dra.sample_rate == 48000
    assert res_dra.native_sample_rate == 48000
    assert abs(res_dra.frame_rate_hz - 100.0) < 1e-4
    assert "vocode_48k" in res_dra.timings_ms
    assert len(res_dra.audio) > 24000 and np.isfinite(res_dra.audio).all()

    # 2) Reference Audio Transfer + Singing Autotune on 100 fps grid
    ref_48_p = tmp_path / "refs" / "ref48.wav"
    sf.write(str(ref_48_p), parts[0], 48000)
    analysis = eng2.analyze_reference(ref_48_p, voice_id=v48.id)
    assert abs(analysis["frame_rate_hz"] - 100.0) < 1e-4

    res_ref = eng2.generate(
        SynthesisRequest(
            voice_id=v48.id,
            transcript=lines[0],
            reference_audio_path=str(ref_48_p),
            autotune=AutotuneSettings(enabled=True, mode="pre", key="auto", scale="major", strength=0.85),
        ),
        save_history=False,
    )
    assert res_ref.sample_rate == 48000
    assert abs(res_ref.frame_rate_hz - 100.0) < 1e-4
    assert res_ref.align_score is not None and res_ref.align_score > -5.0
    assert len(res_ref.audio) > 24000 and np.isfinite(res_ref.audio).all()

    # 3) Optional RVC Direct F0 Lock check with SB2025 at 100 fps
    if SB2025_RVC.exists():
        res_rvc = eng2.generate(
            SynthesisRequest(
                voice_id=v48.id,
                transcript=lines[0],
                reference_audio_path=str(ref_48_p),
                rvc=RVCSettings(enabled=True, model_path=str(SB2025_RVC), f0_lock=True),
            ),
            save_history=False,
        )
        assert res_rvc.used_rvc is True
        assert res_rvc.sample_rate == 40000
        assert len(res_rvc.audio) > 20000 and np.isfinite(res_rvc.audio).all()

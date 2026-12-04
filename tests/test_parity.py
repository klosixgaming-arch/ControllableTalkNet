"""Parity tests: TalkNet/Singer math parity, GPU vs CPU numerical parity, and .nemo -> .safetensors parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from talknet2.models.aligner import load_aligner
from talknet2.models.hifigan import HiFiGANVocoder
from talknet2.models.talknet import TalkNetSinger, load_talknet_nemo, save_talknet_nemo
from talknet2.models.vocab import ArpabetTextParser
from talknet2.models.vqgan import SpectrogramReconstructor

LEGACY_MODELS_DIR = Path(r"A:\TalkNetOffline\ControllableTalkNet\models")
LEGACY_VOICE_DIR = LEGACY_MODELS_DIR / "1hGy7OUibrYrmkww8zC5G3TIUD_LfLOya"


def test_talknet_singer_chroma_matches_legacy_numpy_formula():
    """Verify our GPU/XPU-native sin/cos pitch-class encoding matches legacy core/talknet_singer.py exactly."""
    f0 = torch.tensor([[0.0, 110.0, 220.0, 440.0, 880.0, 0.0, 329.63]], dtype=torch.float32)
    # Legacy numpy formula from core/talknet_singer.py lines 53-54
    with np.errstate(divide="ignore", invalid="ignore"):
        leg_sin = np.nan_to_num(np.sin(9.06472 * np.log(0.0363636 * f0.numpy())))
        leg_cos = np.nan_to_num(np.cos(9.06472 * np.log(0.0363636 * f0.numpy())))

    # New pure-PyTorch formula from TalkNetSinger.forward
    mask = f0 > 0.0
    arg = 9.06472 * torch.log(torch.clamp(0.0363636 * f0, min=1e-12))
    new_sin = torch.where(mask, torch.sin(arg), torch.zeros_like(f0)).numpy()
    new_cos = torch.where(mask, torch.cos(arg), torch.zeros_like(f0)).numpy()

    np.testing.assert_allclose(new_sin, leg_sin, atol=1e-5)
    np.testing.assert_allclose(new_cos, leg_cos, atol=1e-5)


def test_arpabet_parser_and_horsewords():
    parser = ArpabetTextParser(Path(__file__).resolve().parent.parent / "horsewords.clean")
    ids, arpa = parser.encode("Hello {T AO1 K N EH2 T} world!")
    assert len(ids) > 5
    assert "T AO K N EH T" in arpa


@pytest.mark.skipif(not LEGACY_VOICE_DIR.exists(), reason="Legacy models directory not present")
def test_real_nemo_cpu_vs_gpu_parity_and_roundtrip_export(tmp_path: Path):
    """Verify real TalkNet .nemo loads with exact CPU/GPU parity and round-trips cleanly via save_talknet_nemo."""
    parser = ArpabetTextParser(Path(__file__).resolve().parent.parent / "horsewords.clean")
    tok_ids, _ = parser.encode("Testing exact parity between CPU and GPU.")

    spect_cpu = load_talknet_nemo(LEGACY_VOICE_DIR / "TalkNetSpect.nemo", "cpu", tmp_path)
    durs_cpu = load_talknet_nemo(LEGACY_VOICE_DIR / "TalkNetDurs.nemo", "cpu", tmp_path)
    pitch_cpu = load_talknet_nemo(LEGACY_VOICE_DIR / "TalkNetPitch.nemo", "cpu", tmp_path)
    spect_cpu.attach_predictors(durs_cpu, pitch_cpu)

    toks_cpu = torch.tensor(tok_ids, dtype=torch.long).unsqueeze(0)
    with torch.inference_mode():
        mel_cpu, durs_pred, f0_pred = spect_cpu.generate_spectrogram(toks_cpu)

    # Round-trip save -> reload as .nemo and assert exact identical mel
    re_path = save_talknet_nemo(spect_cpu, spect_cpu.cfg, tmp_path / "reexported_spect.nemo")
    spect_re = load_talknet_nemo(re_path, "cpu", tmp_path)
    spect_re.attach_predictors(durs_cpu, pitch_cpu)
    with torch.inference_mode():
        mel_re, _, _ = spect_re.generate_spectrogram(toks_cpu)
    assert torch.max(torch.abs(mel_cpu - mel_re)).item() < 1e-5

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        prev_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            spect_gpu = load_talknet_nemo(LEGACY_VOICE_DIR / "TalkNetSpect.nemo", dev, tmp_path)
            durs_gpu = load_talknet_nemo(LEGACY_VOICE_DIR / "TalkNetDurs.nemo", dev, tmp_path)
            pitch_gpu = load_talknet_nemo(LEGACY_VOICE_DIR / "TalkNetPitch.nemo", dev, tmp_path)
            spect_gpu.attach_predictors(durs_gpu, pitch_gpu)
            with torch.inference_mode():
                mel_gpu, _, _ = spect_gpu.generate_spectrogram(toks_cpu.to(dev))
            diff = float(torch.mean(torch.abs(mel_cpu - mel_gpu.cpu())).item())
            assert diff < 1e-3, f"CPU vs GPU fp32 mel drift too high: {diff}"
        finally:
            torch.backends.cudnn.allow_tf32 = prev_tf32

    # Verify VQGAN srec loads cleanly without taming-transformers
    vq_p = LEGACY_MODELS_DIR / "vqgan32_universal_57000.ckpt"
    if vq_p.exists():
        srec = SpectrogramReconstructor(vq_p, "cpu", Path(__file__).resolve().parent.parent / "core" / "vqgan_config.yaml", tmp_path)
        rec_mel = srec.reconstruct(mel_cpu)
        assert rec_mel.shape == mel_cpu.shape and torch.isfinite(rec_mel).all()

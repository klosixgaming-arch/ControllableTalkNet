"""End-to-end pipeline, ONNX Runtime cross-vendor vocoder, RVC Direct F0 Lock, and FastAPI tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from server import app as server_module
from talknet2.audio.autotune import AutotuneSettings
from talknet2.config import AppConfig
from talknet2.models.hifigan import HiFiGANVocoder
from talknet2.models.onnx_runtime import OnnxVocoderSession, export_hifigan_to_onnx
from talknet2.pipeline import ControllableTalkNet2, SynthesisRequest
from talknet2.rvc.inference import RVCSettings

LEGACY_MODELS_DIR = Path(r"A:\TalkNetOffline\ControllableTalkNet\models")
LEGACY_VOICE_ID = "1hGy7OUibrYrmkww8zC5G3TIUD_LfLOya"
PRETRAINED_RVC_G = Path(__file__).resolve().parent.parent / ".cache" / "assets" / "pretrained_v2" / "f0G40k.pth"


@pytest.mark.skipif(not (LEGACY_MODELS_DIR / LEGACY_VOICE_ID).exists(), reason="Legacy models not present")
def test_full_pipeline_reference_autotune_srec_rvc_and_onnx(tmp_path: Path):
    cfg = AppConfig.load()
    cfg.outputs_dir = str(tmp_path / "outputs")
    cfg.reference_dir = str(tmp_path / "refs")
    cfg.ensure_dirs()

    eng = ControllableTalkNet2(cfg)

    # 1) Text-only DRA synthesis -> default 48 kHz NovaSR super-resolution
    res_dra = eng.generate(
        SynthesisRequest(
            voice_id=LEGACY_VOICE_ID,
            transcript="Singing a melody with Controllable TalkNet two point zero.",
            disable_reference=True,
            use_superres=True,
        )
    )
    assert res_dra.sample_rate == 48000
    assert len(res_dra.audio) > 32000
    ref_wav = tmp_path / "refs" / "test_ref.wav"
    sf.write(str(ref_wav), res_dra.audio, res_dra.sample_rate)

    # 2) Reference transfer + Singing Autotune (pre) + GPU VQGAN srec + 32 kHz HiFi-SR
    res_ref = eng.generate(
        SynthesisRequest(
            voice_id=LEGACY_VOICE_ID,
            transcript="Singing a melody with Controllable TalkNet two point zero.",
            reference_audio_path=str(ref_wav),
            pitch_shift_semitones=2.0,
            autotune=AutotuneSettings(enabled=True, mode="pre", key="auto", scale="major", strength=0.9),
            use_srec=True,
            use_superres=True,
            superres_mode="hifisr",
        )
    )
    assert res_ref.sample_rate == 32000
    assert res_ref.align_score is not None and res_ref.align_score > -5.0
    assert res_ref.detected_key is not None

    # 3) Reference transfer + Singing Autotune + RVC v2 with Direct F0 Lock (40 kHz!)
    if PRETRAINED_RVC_G.exists():
        res_rvc = eng.generate(
            SynthesisRequest(
                voice_id=LEGACY_VOICE_ID,
                transcript="Singing a melody with Controllable TalkNet two point zero.",
                reference_audio_path=str(ref_wav),
                autotune=AutotuneSettings(enabled=True, mode="pre", key="auto", scale="major", strength=0.9),
                rvc=RVCSettings(enabled=True, model_path=str(PRETRAINED_RVC_G), f0_lock=True),
            )
        )
        assert res_rvc.used_rvc is True
        assert res_rvc.sample_rate == 40000
        assert len(res_rvc.audio) > 20000

    # 4) Verify cross-vendor ONNX Runtime export & execution of HiFi-GAN
    voc = HiFiGANVocoder(LEGACY_MODELS_DIR / LEGACY_VOICE_ID / "hifiganmodel", "config_v1", "cpu")
    onnx_p = export_hifigan_to_onnx(voc.generator, LEGACY_MODELS_DIR / LEGACY_VOICE_ID / "hifiganmodel", tmp_path)
    sess = OnnxVocoderSession(onnx_p, device_hint="cpu")
    dummy_mel = np.random.randn(1, 80, 32).astype(np.float32)
    y_onnx = sess.run(dummy_mel)
    assert y_onnx.shape == (1, 1, 32 * 256) and np.isfinite(y_onnx).all()


@pytest.mark.skipif(not (LEGACY_MODELS_DIR / LEGACY_VOICE_ID).exists(), reason="Legacy models not present")
def test_fastapi_endpoints_smoke(tmp_path: Path):
    cfg = AppConfig.load()
    cfg.outputs_dir = str(tmp_path / "outputs")
    cfg.reference_dir = str(tmp_path / "refs")
    cfg.ensure_dirs()
    server_module._engine = ControllableTalkNet2(cfg)

    client = TestClient(server_module.app)

    r_root = client.get("/")
    assert r_root.status_code == 200 and "ControllableTalkNet" in r_root.text

    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    assert "system" in r_sys.json() and "scales" in r_sys.json()

    r_voices = client.get("/api/voices")
    assert r_voices.status_code == 200
    assert any(v["id"] == LEGACY_VOICE_ID for v in r_voices.json()["voices"])

    r_syn = client.post(
        "/api/synthesize",
        json={
            "voice_id": LEGACY_VOICE_ID,
            "transcript": "Hello from the new FastAPI studio!",
            "disable_reference": True,
            "use_superres": True,
        },
    )
    assert r_syn.status_code == 200, r_syn.text
    body = r_syn.json()
    assert body["audio_url"].startswith("/api/outputs/")
    assert client.get(body["audio_url"]).status_code == 200

    r_hist = client.get("/api/history")
    assert r_hist.status_code == 200 and len(r_hist.json()["items"]) >= 1

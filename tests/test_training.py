"""End-to-end training tests: 48kHz+22kHz dataset slicing, TalkNet .nemo training/export, and RVC v2 training/FAISS export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from talknet2.config import AppConfig
from talknet2.model_manager import ModelManager
from talknet2.models.talknet import load_talknet_nemo
from talknet2.models.vocab import ArpabetTextParser
from talknet2.pipeline import ControllableTalkNet2, SynthesisRequest
from talknet2.rvc.inference import RVCEngine, RVCSettings
from talknet2.training.dataset_prep import DatasetProject
from talknet2.training.talknet_trainer import TalkNetTrainConfig, train_voice_pipeline

LEGACY_MODELS_DIR = Path(r"A:\TalkNetOffline\ControllableTalkNet\models")
LEGACY_VOICE_ID = "1hGy7OUibrYrmkww8zC5G3TIUD_LfLOya"


@pytest.mark.skipif(not (LEGACY_MODELS_DIR / LEGACY_VOICE_ID).exists(), reason="Legacy models not present")
def test_dataset_slice_and_joint_talknet_plus_rvc_training(tmp_path: Path):
    """
    Runs a real 1-epoch end-to-end test of:
    1. Raw 48 kHz audio -> VAD slice preserving 48 kHz master + 22.05 kHz TalkNet clips
    2. TalkNetDurs + TalkNetPitch + TalkNetSpect training -> exports valid .nemo files
    3. RVC v2 training right after on the 48 kHz clips -> exports valid .pth + FAISS .index
    4. Reloads the newly trained voice AND converts audio with its newly trained RVC model!
    """
    cfg = AppConfig.load()
    cfg.models_dir = str(tmp_path / "models")
    cfg.rvc_models_dir = str(tmp_path / "models" / "rvc")
    cfg.training_dir = str(tmp_path / "training_runs")
    cfg.outputs_dir = str(tmp_path / "outputs")
    cfg.ensure_dirs()

    # Synthesize 2 real speech phrases via DRA to form a clean synthetic training source
    eng = ControllableTalkNet2(cfg)
    lines = [
        "Hello world, this is training sample one.",
        "Controllable TalkNet two trains voices fast and clean.",
    ]
    sr_master = 48000
    parts = []
    for line in lines:
        res = eng.generate(
            SynthesisRequest(voice_id=LEGACY_VOICE_ID, transcript=line, disable_reference=True, use_superres=True),
            save_history=False,
        )
        # Resample up to 48kHz to mimic raw studio source
        from talknet2.audio.io import resample_audio

        parts.append(resample_audio(res.audio, res.sample_rate, sr_master))
        parts.append(np.zeros(int(0.6 * sr_master), dtype=np.float32))
    raw_wav = np.concatenate(parts)

    proj = DatasetProject(Path(cfg.training_dir), "TestTrainedVoice")
    raw_path = proj.raw_dir / "source_recording.wav"
    sf.write(str(raw_path), raw_wav, sr_master, subtype="PCM_16")

    clips = proj.slice_all_raw(min_sec=1.0, max_sec=9.5, silence_db=-35.0)
    assert len(clips) >= 2
    # Confirm 48 kHz master AND 22.05 kHz TalkNet clips both exist at their exact sample rates!
    _, sr48 = sf.read(str(proj.wavs_48k / clips[0].filename))
    _, sr22 = sf.read(str(proj.wavs_22k / clips[0].filename))
    assert sr48 == 48000 and sr22 == 22050

    # Assign transcripts (skipping slow Whisper download inside unit test; Whisper tested independently)
    for i, c in enumerate(clips):
        c.text = lines[i % len(lines)]
        c.enabled = True
    proj.save_clips(clips)

    mm = ModelManager(cfg)
    parser = ArpabetTextParser(cfg.horsewords_path)
    out = train_voice_pipeline(
        project=proj,
        voice_name="TestTrainedVoice",
        output_models_dir=Path(cfg.models_dir),
        model_manager=mm,
        parser=parser,
        device=eng.device,
        cache_dir=Path(cfg.cache_dir),
        train_cfg=TalkNetTrainConfig(
            mode="talknet_and_rvc",
            preset="custom",
            talknet_sample_rate=22050,
            durs_epochs=1,
            pitch_epochs=1,
            spect_epochs=1,
            batch_size=2,
            warmstart_voice_id=LEGACY_VOICE_ID,
            rvc_sample_rate=40000,
            rvc_epochs=1,
            rvc_batch_size=2,
        ),
    )

    out_dir = Path(out["output_dir"])
    assert (out_dir / "TalkNetDurs.nemo").exists()
    assert (out_dir / "TalkNetPitch.nemo").exists()
    assert (out_dir / "TalkNetSpect.nemo").exists()
    assert (out_dir / "f0_info.json").exists()
    assert (out_dir / "hifiganmodel").exists()
    assert Path(out["rvc_model"]).exists()

    # Reload newly trained voice in ControllableTalkNet2 AND run inference with its paired RVC!
    eng2 = ControllableTalkNet2(cfg)
    voices = eng2.models.list_voices()
    trained_v = next((v for v in voices if v.id == proj.slug), None)
    assert trained_v is not None and trained_v.rvc_model is not None

    res_final = eng2.generate(
        SynthesisRequest(
            voice_id=trained_v.id,
            transcript="Testing my brand new trained voice with RVC!",
            disable_reference=True,
            rvc=RVCSettings(enabled=True),
        ),
        save_history=False,
    )
    assert res_final.used_rvc is True
    assert res_final.sample_rate == 40000
    assert len(res_final.audio) > 10000 and np.isfinite(res_final.audio).all()

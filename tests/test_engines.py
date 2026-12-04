"""Unit and API integration tests for VoxCPM2 LoRA and Seed-VC V1 44 kHz F0 engines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from talknet2.config import AppConfig
from talknet2.engines import (
    SeedVCSettings,
    VoxCPM2Settings,
    build_subprocess_env,
    build_super_prompt,
    engine_status,
)
from talknet2.model_manager import ModelManager
from talknet2.pipeline import SynthesisRequest
from talknet2.training.dataset_prep import DatasetClip
from talknet2.training.talknet_trainer import PRESETS, TalkNetTrainConfig, _preflight_check


def test_model_manager_discovers_voxcpm2_and_seedvc_without_polluting_rvc(tmp_path: Path):
    models_dir = tmp_path / "models"
    rvc_dir = models_dir / "rvc"
    cache_dir = tmp_path / ".cache"
    models_dir.mkdir()
    rvc_dir.mkdir()
    cache_dir.mkdir()

    # Create a voice folder that ONLY has VoxCPM2 LoRA + Seed-VC V1 F0 (no .nemo files!)
    vdir = models_dir / "ChampionVoice"
    (vdir / "voxcpm2_lora").mkdir(parents=True)
    (vdir / "voxcpm2_lora" / "lora_weights.safetensors").write_bytes(b"fake_lora")
    (vdir / "seedvc_v1_f0").mkdir(parents=True)
    (vdir / "seedvc_v1_f0" / "ft_model.pth").write_bytes(b"fake_seedvc")
    (vdir / "seedvc_v1_f0" / "config.yml").write_text("sr: 44100\n", encoding="utf-8")
    (vdir / "seedvc_v1_f0" / "target_prompt.wav").write_bytes(b"RIFF")
    # Also place a real paired RVC .pth at root of voice folder
    (vdir / "ChampionVoice_rvc.pth").write_bytes(b"fake_rvc")
    (vdir / "talknet2_meta.json").write_text(json.dumps({"name": "Champion Voice"}), encoding="utf-8")

    cfg = AppConfig(
        models_dir=str(models_dir),
        extra_model_dirs=[],
        rvc_models_dir=str(rvc_dir),
        cache_dir=str(cache_dir),
        outputs_dir=str(tmp_path / "outputs"),
        archive_dir=str(tmp_path / "outputs" / "archived"),
        training_dir=str(tmp_path / "training"),
        reference_dir=str(tmp_path / "refs"),
    )
    mm = ModelManager(cfg)
    voices = mm.list_voices()
    assert len(voices) == 1
    v = voices[0]
    assert v.id == "ChampionVoice"
    assert v.name == "Champion Voice"
    assert v.has_talknet is False
    assert v.has_voxcpm2_lora is True
    assert v.has_seedvc_v1_f0 is True
    assert v.is_singing is True
    assert v.sample_rate == 48000
    assert v.rvc_model is not None and v.rvc_model.endswith("ChampionVoice_rvc.pth")

    # Ensure Seed-VC ft_model.pth is NOT listed as an RVC model
    rvc_models = mm.list_rvc_models()
    names = [m["name"] for m in rvc_models]
    assert "ChampionVoice_rvc" in names
    assert "ft_model" not in names


def test_build_super_prompt_concatenates_clean_44k(tmp_path: Path):
    sr = 44100
    clips: list[Path] = []
    for i in range(4):
        t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        wav = (0.2 * np.sin(2.0 * np.pi * (220.0 + i * 40.0) * t)).astype(np.float32)
        p = tmp_path / f"clip_{i}.wav"
        sf.write(str(p), wav, sr, subtype="PCM_16")
        clips.append(p)

    out = build_super_prompt(clips, tmp_path / "super.wav", max_sec=14.0)
    assert out.exists()
    info = sf.info(str(out))
    assert info.samplerate == 44100
    assert 7.5 <= info.duration <= 15.0


def test_train_config_and_preflight_for_new_modes(tmp_path: Path):
    for tier in ("quick", "standard", "best"):
        assert PRESETS[tier]["voxcpm2_steps"] > 0
        assert PRESETS[tier]["seedvc_steps"] > 0

    clip_no_text = [DatasetClip(id="c1", filename="c1.wav", duration_sec=3.0, text="", raw_text="", enabled=True)]
    clip_with_text = [DatasetClip(id="c1", filename="c1.wav", duration_sec=3.0, text="Hello world", raw_text="Hello world", enabled=True)]

    # Seed-VC V1 F0 does not require transcripts
    _preflight_check(clip_no_text, TalkNetTrainConfig(mode="seedvc_v1_f0"), tmp_path)

    # VoxCPM2 LoRA does require transcripts
    raised = False
    try:
        _preflight_check(clip_no_text, TalkNetTrainConfig(mode="voxcpm2_lora"), tmp_path)
    except RuntimeError:
        raised = True
    assert raised
    _preflight_check(clip_with_text, TalkNetTrainConfig(mode="voxcpm2_lora"), tmp_path)


def test_synthesis_request_and_subprocess_env(tmp_path: Path):
    req = SynthesisRequest(
        voice_id="Queenvoiceover2",
        transcript="Ayo Patrick",
        engine="voxcpm2",
        voxcpm2=VoxCPM2Settings(mode="style_lora", style_prompt="(energetic, sassy)", inference_timesteps=25),
        seedvc=SeedVCSettings(auto_f0_adjust=True, diffusion_steps=45),
    )
    assert req.engine == "voxcpm2"
    assert req.voxcpm2.inference_timesteps == 25
    assert req.seedvc.diffusion_steps == 45

    env_cpu = build_subprocess_env(torch.device("cpu"))
    assert env_cpu["CUDA_VISIBLE_DEVICES"] == ""
    assert env_cpu["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"

    st = engine_status(tmp_path)
    assert "voxcpm" in st and "seedvc" in st
    assert st["voxcpm"]["installed"] is False

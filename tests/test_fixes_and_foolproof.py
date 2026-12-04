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

    # Verify HTML & CSS expose System light/dark mode + 1-click Auto-Train + Advanced Train + GPU pickers
    html = client.get("/").text
    assert "theme-select" in html and "ctn2_theme" in html
    assert "btn-train-auto" in html and "chk-fix-ay" in html and "48 kHz (Default)" in html
    assert "topbar-gpu-select" in html and "train-device" in html and "cfg-train-device" in html
    assert "btn-toggle-advanced" in html and "advanced-train-drawer" in html
    assert "btn-train-stop-early" in html and "train-auto-stop" in html and "whisper-large-v3-turbo" in html
    css = client.get("/static/styles.css").text
    assert "prefers-color-scheme: light" in css and ':root[data-theme="light"]' in css
    r_stop = client.post("/api/train/stop-early")
    assert r_stop.status_code == 200 and r_stop.json()["stopping_early"] is False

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


def test_48k_11block_warmstart_config_and_multi_gpu_selection():
    """Verify 11-block 48k config, pretrained key alignment, Whisper default, GPU enumeration, and job metrics."""
    import threading
    from talknet2.device import get_system_info, select_device
    from talknet2.models.talknet import read_nemo_archive
    from talknet2.training.jobs import TrainingJobManager
    from talknet2.training.talknet_trainer import _default_spect_cfg, _prepare_spect_model

    cfg_def = AppConfig()
    assert cfg_def.whisper_model == "openai/whisper-large-v3-turbo"
    assert cfg_def.train_device == "same"

    spect_48 = _default_spect_cfg(is_singer=False, sample_rate=48000)
    kernels = [b["kernel"][0] for b in spect_48["model"]["jasper"]]
    assert kernels == [3, 5, 7, 9, 13, 15, 17, 21, 23, 25, 1]

    pre_dir = Path(__file__).resolve().parent.parent / ".cache" / "assets" / "talknet_pretrained"
    if (pre_dir / "talknet_spect.nemo").exists():
        m48, _, loaded_exact, _ = _prepare_spect_model(pre_dir, 48000, 256, False)
        assert loaded_exact is False
        _, pre_sd = read_nemo_archive(pre_dir / "talknet_spect.nemo")
        own_non_prep = {k for k in m48.state_dict() if not k.startswith("preprocessor.")}
        matched = {k for k in own_non_prep if k in pre_sd and m48.state_dict()[k].shape == pre_sd[k].shape}
        assert own_non_prep - matched == {"proj.weight", "proj.bias"}

    sys_info = get_system_info()
    for acc in sys_info["accelerators"]:
        assert "device_id" in acc and "label" in acc
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        best_idx = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        assert select_device("auto") == torch.device(f"cuda:{best_idx}")
        assert select_device("cuda:0") == torch.device("cuda:0")

    jm = TrainingJobManager()
    assert jm.stop_early() is False
    gate = threading.Event()
    saw_stop = threading.Event()

    def fake_job(cb, _cancel_ev, stop_ev):
        cb({"stage": "TalkNetSpect (48k)", "epoch": 1, "total_epochs": 10, "loss": 1.25, "val_loss": 1.4, "best_loss": 1.4, "best_epoch": 1, "lr": 3e-4, "patience": 0, "max_patience": 10})
        gate.set()
        stop_ev.wait(timeout=3.0)
        if stop_ev.is_set():
            saw_stop.set()
        return {"ok": True}

    st = jm.start_job("train", "TestMetrics", fake_job)
    assert gate.wait(timeout=3.0)
    assert jm.stop_early(st.job_id) is True
    assert saw_stop.wait(timeout=3.0)
    snap = jm.get(st.job_id)
    assert snap is not None and snap["metrics"]["val_loss"] == 1.4 and snap["metrics"]["best_epoch"] == 1
    assert snap["loss_history"][0]["val_loss"] == 1.4


def test_resume_rvc_pretrains_history_archive_and_deletes(tmp_path: Path, monkeypatch):
    import json
    from fastapi.testclient import TestClient
    import server.app as sa
    from talknet2.config import AppConfig
    from talknet2.pipeline import ControllableTalkNet2
    from talknet2.rvc.trainer import RVC_PRETRAINS, RVCTrainConfig, list_rvc_pretrains
    from talknet2.training.talknet_trainer import DatasetProject, get_project_resume_info

    # 1. Multi-pretrain catalog + TITAN default
    expected_keys = {"titan", "snowie_v31", "klm43", "ov2_super", "rin_e3", "default"}
    assert expected_keys.issubset(set(RVC_PRETRAINS.keys()))
    listed = list_rvc_pretrains()
    assert len(listed) >= len(expected_keys)
    assert listed[0]["id"] == "titan"
    assert RVCTrainConfig().pretrain == "titan"

    # 2. Isolated config + archive directory
    ext_dir = tmp_path / "ext_models"
    cfg = AppConfig(
        device="cpu",
        train_device="cpu",
        models_dir=str(tmp_path / "models"),
        extra_model_dirs=[str(ext_dir)],
        rvc_models_dir=str(tmp_path / "rvc"),
        cache_dir=str(tmp_path / "cache"),
        outputs_dir=str(tmp_path / "outputs"),
        archive_dir=str(tmp_path / "outputs" / "archived_audio_clips"),
        training_dir=str(tmp_path / "training_runs"),
        reference_dir=str(tmp_path / "refs"),
    )
    cfg.ensure_dirs()
    assert Path(cfg.archive_dir).is_dir()

    eng = ControllableTalkNet2(cfg)
    monkeypatch.setattr(sa, "_engine", eng)
    client = TestClient(sa.app)

    # 3. /api/system exposes pretrains & / HTML preserves old markers + adds new UI
    sys_resp = client.get("/api/system")
    assert sys_resp.status_code == 200
    sys_data = sys_resp.json()
    assert "rvc_pretrains" in sys_data
    assert sys_data["rvc_pretrains"][0]["id"] == "titan"

    html = client.get("/").text
    for required in (
        "theme-select",
        "ctn2_theme",
        "btn-train-auto",
        "chk-fix-ay",
        "48 kHz (Default)",
        "tab-history",
        "btn-train-resume",
        "train-launch-overlay",
        "btn-toggle-pianoroll",
        "piano-roll-drawer",
        "train-rvc-pretrain",
        "confirm-modal",
        "slider-head",
        "history-list",
    ):
        assert required in html, f"Missing UI marker: {required}"

    # 4. History & Archive lifecycle
    out_dir = Path(cfg.outputs_dir)
    arch_dir = Path(cfg.archive_dir)
    (out_dir / "clip_001.wav").write_bytes(b"RIFFdummywav")
    (out_dir / "clip_001.json").write_text(
        json.dumps({"id": "clip_001", "filename": "clip_001.wav", "text": "hello"}),
        encoding="utf-8",
    )

    h_active = client.get("/api/history?archived=false")
    assert h_active.status_code == 200
    assert [i["id"] for i in h_active.json()["items"]] == ["clip_001"]
    assert isinstance(h_active.json()["items"][0]["timestamp"], int)

    arch_resp = client.post("/api/history/clip_001/archive")
    assert arch_resp.status_code == 200
    assert (arch_dir / "clip_001.wav").exists()
    assert (arch_dir / "clip_001.json").exists()
    assert not (out_dir / "clip_001.wav").exists()

    assert client.get("/api/history?archived=false").json()["items"] == []
    h_arch = client.get("/api/history?archived=true").json()["items"]
    assert len(h_arch) == 1 and h_arch[0]["id"] == "clip_001"
    assert h_arch[0]["audio_url"] == "/api/outputs/archived/clip_001.wav"
    assert client.get("/api/outputs/archived/clip_001.wav").status_code == 200

    unarch_resp = client.post("/api/history/clip_001/unarchive")
    assert unarch_resp.status_code == 200
    assert (out_dir / "clip_001.wav").exists()
    assert not (arch_dir / "clip_001.wav").exists()

    assert client.post("/api/history/clip_001/archive").status_code == 200
    del_hist = client.delete("/api/history/clip_001?archived=true")
    assert del_hist.status_code == 200 and del_hist.json()["deleted"] is True
    assert not (arch_dir / "clip_001.wav").exists()
    assert not (arch_dir / "clip_001.json").exists()

    # 5. Resume detection + managed vs external read-only deletion
    managed_vdir = Path(cfg.models_dir) / "myvoice"
    managed_vdir.mkdir(parents=True, exist_ok=True)
    (managed_vdir / "TalkNetSpect.nemo").write_bytes(b"nemo")
    (managed_vdir / "myvoice_rvc.pth").write_bytes(b"pth")

    ext_vdir = ext_dir / "ext_legacy_ro"
    ext_vdir.mkdir(parents=True, exist_ok=True)
    (ext_vdir / "TalkNetSpect.nemo").write_bytes(b"nemo")

    proj = DatasetProject(Path(cfg.training_dir), "myvoice")
    proj.root.mkdir(parents=True, exist_ok=True)
    (proj.root / "rvc_resume.pt").write_bytes(b"ckpt")
    (proj.root / "rvc_resume_meta.json").write_text(
        json.dumps({"epoch": 15, "pretrain": "titan"}),
        encoding="utf-8",
    )

    rinfo = get_project_resume_info(proj, Path(cfg.models_dir))
    assert rinfo["can_resume"] is True
    assert rinfo["has_talknet"] is True
    assert rinfo["has_rvc_resume"] is True
    assert rinfo["rvc_resume_epoch"] == 15
    assert rinfo["rvc_pretrain"] == "titan"
    assert rinfo["has_rvc_model"] is True

    # Delete training session
    del_proj = client.delete("/api/train/projects/myvoice")
    assert del_proj.status_code == 200 and del_proj.json()["deleted"] is True
    assert not proj.root.exists()

    # Delete managed voice succeeds; external read-only voice returns 403
    voices = {v["id"]: v for v in client.get("/api/voices").json()["voices"]}
    assert voices["myvoice"]["deletable"] is True
    assert voices["ext_legacy_ro"]["deletable"] is False

    assert client.delete("/api/voices/myvoice").status_code == 200
    assert not managed_vdir.exists()

    ro_del = client.delete("/api/voices/ext_legacy_ro")
    assert ro_del.status_code == 403
    assert ext_vdir.exists()

    # Delete managed RVC model + sibling index succeeds; external RVC returns 403
    rvc_pth = Path(cfg.rvc_models_dir) / "custom.pth"
    rvc_idx = Path(cfg.rvc_models_dir) / "custom.index"
    rvc_pth.write_bytes(b"pth")
    rvc_idx.write_bytes(b"idx")
    ext_pth = tmp_path / "outside.pth"
    ext_pth.write_bytes(b"ext")

    assert client.delete("/api/rvc/models", params={"path": str(rvc_pth)}).status_code == 200
    assert not rvc_pth.exists() and not rvc_idx.exists()

    ext_rvc_del = client.delete("/api/rvc/models", params={"path": str(ext_pth)})
    assert ext_rvc_del.status_code == 403
    assert ext_pth.exists()


def test_talknet_22k_default_ref_transcript_memory_and_rvc_smooth_label(tmp_path: Path, monkeypatch):
    import json
    import soundfile as sf
    from fastapi.testclient import TestClient
    import server.app as sa
    from talknet2.config import AppConfig
    from talknet2.pipeline import ControllableTalkNet2
    from talknet2.training.talknet_trainer import TalkNetTrainConfig

    # 1. Clean 22.05 kHz TalkNet default + 48 kHz RVC default
    tcfg = TalkNetTrainConfig()
    assert tcfg.talknet_sample_rate == 22050
    assert tcfg.rvc_sample_rate == 48000
    spayload = sa.StartTrainPayload(voice_name="demo")
    assert spayload.talknet_sample_rate == 22050
    assert spayload.rvc_sample_rate == 48000

    # 2. Isolated engine & TestClient
    cfg = AppConfig(
        device="cpu",
        train_device="cpu",
        models_dir=str(tmp_path / "models"),
        rvc_models_dir=str(tmp_path / "rvc"),
        cache_dir=str(tmp_path / "cache"),
        outputs_dir=str(tmp_path / "outputs"),
        archive_dir=str(tmp_path / "outputs" / "archived_audio_clips"),
        training_dir=str(tmp_path / "training_runs"),
        reference_dir=str(tmp_path / "refs"),
    )
    cfg.ensure_dirs()
    eng = ControllableTalkNet2(cfg)
    monkeypatch.setattr(sa, "_engine", eng)
    client = TestClient(sa.app)

    html = client.get("/").text
    assert '<option value="22050" selected>' in html
    assert "48 kHz (Default)" in html

    # 3. Reference transcript persistence + history backfill on an analyzed audio track
    ref_wav = Path(cfg.reference_dir) / "sample_ref.wav"
    sr = 22050
    t = np.linspace(0.0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
    sf.write(str(ref_wav), 0.25 * np.sin(2.0 * np.pi * 220.0 * t), sr)

    # Backfill case: no .meta yet, but outputs/*.json already has this reference track
    hist_json = Path(cfg.outputs_dir) / "hist_backfill.json"
    hist_json.write_text(
        json.dumps(
            {
                "id": "hist_backfill",
                "filename": "hist_backfill.wav",
                "transcript": "Recovered previous transcript from history.",
                "settings": {"reference_audio_path": str(ref_wav)},
            }
        ),
        encoding="utf-8",
    )
    listed = client.get("/api/references").json()["files"]
    assert len(listed) == 1
    assert listed[0]["transcript"] == "Recovered previous transcript from history."

    # PUT /api/references/transcript persists updated manual edit and /api/references/analyze returns saved_transcript
    put_resp = client.put(
        "/api/references/transcript",
        json={"path": str(ref_wav), "transcript": "Updated remembered reference line."},
    )
    assert put_resp.status_code == 200 and put_resp.json()["saved"] is True

    # Stub pitch extraction cleanly so analyze endpoint stays lightweight in CPU unit test
    class _StubPitch:
        def extract_talknet_f0(self, audio, method="rmvpe", hop_length=256, sr=22050, target_frames=None):
            from talknet2.audio.pitch import PitchResult

            n = max(1, target_frames or (len(audio) // hop_length))
            f0 = np.full(n, 220.0, dtype=np.float32)
            return PitchResult(f0_voiced=f0, f0_raw=f0, confidence=np.ones(n, dtype=np.float32), extractor=method, frame_rate_hz=sr / hop_length)

    monkeypatch.setattr(eng, "get_pitch_extractor", lambda: _StubPitch())
    an_resp = client.post("/api/references/analyze", json={"path": str(ref_wav)})
    assert an_resp.status_code == 200
    assert an_resp.json()["saved_transcript"] == "Updated remembered reference line."

    # 4. RVC trainer best-mel tracking & smooth label + paired RVC preservation guard
    rvc_trainer_src = (Path(__file__).resolve().parent.parent / "talknet2" / "rvc" / "trainer.py").read_text(encoding="utf-8")
    assert "ema_mel < best_mel - 1e-4 or best_g_sd is None:" in rvc_trainer_src
    assert "smooth={ema_mel:.2f} (best={best_mel:.2f}@{best_epoch})" in rvc_trainer_src

    tn_trainer_src = (Path(__file__).resolve().parent.parent / "talknet2" / "training" / "talknet_trainer.py").read_text(encoding="utf-8")
    assert 'prev_meta.get("rvc_model")' in tn_trainer_src
    assert 'out_voice_dir.glob("*.pth")' in tn_trainer_src


def test_run_bat_auto_open_browser_helper(monkeypatch):
    import threading
    import webbrowser
    import server.app as sa

    run_bat = (Path(__file__).resolve().parent.parent / "run.bat").read_text(encoding="utf-8")
    assert "--open-browser" in run_bat

    assert sa._browser_url("0.0.0.0", 8050) == "http://127.0.0.1:8050"
    assert sa._browser_url("127.0.0.1", 9000) == "http://127.0.0.1:9000"

    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    stop_ev = threading.Event()
    stop_ev.set()
    sa._open_browser_when_ready("127.0.0.1", 8050, stop_ev, timeout_sec=1.0)
    assert opened == []


def test_hallucination_loop_detection_and_small_dataset_talknet_training_rules(tmp_path: Path):
    from talknet2.training.dataset_prep import DatasetClip, DatasetProject, _is_hallucination_text
    from talknet2.training.talknet_trainer import PRESETS, _split_train_val

    assert _is_hallucination_text("Uh-huh-huh-huh-huh-huh-huh-huh-huh", 3.5) is True
    assert _is_hallucination_text("No, I don't hear none.", 2.18) is False
    assert _is_hallucination_text("a" * 200, 2.0) is True

    proj = DatasetProject(tmp_path / "training_runs", "clean_test")
    proj.save_clips(
        [
            DatasetClip(id="clip_0001", filename="c1.wav", duration_sec=2.18, text="No, I don't hear none.", enabled=True, flags=[]),
            DatasetClip(
                id="clip_0002",
                filename="c2.wav",
                duration_sec=3.56,
                text="Uh-huh-huh-huh-huh-huh-huh-huh-huh-huh-huh-huh-huh",
                enabled=True,
                flags=[],
            ),
        ]
    )
    res = proj.auto_clean_clips()
    assert res["disabled_count"] == 1
    after = {c.id: c for c in proj.load_clips()}
    assert after["clip_0001"].enabled is True
    assert after["clip_0002"].enabled is False
    assert "hallucination" in (after["clip_0002"].flags or [])

    tr68, val68 = _split_train_val([{"i": i} for i in range(68)])
    assert len(tr68) == 68 and len(val68) == 0

    tr200, val200 = _split_train_val([{"i": i} for i in range(200)])
    assert len(tr200) == 176 and len(val200) == 24

    assert PRESETS["standard"]["spect_epochs"] == 300


def test_direct_rvc_toggle_skips_talknet_and_saves_history(tmp_path: Path, monkeypatch):
    import json
    import soundfile as sf
    from fastapi.testclient import TestClient
    import server.app as sa
    from talknet2.config import AppConfig
    from talknet2.pipeline import ControllableTalkNet2

    cfg = AppConfig(
        device="cpu",
        train_device="cpu",
        models_dir=str(tmp_path / "models"),
        rvc_models_dir=str(tmp_path / "rvc"),
        cache_dir=str(tmp_path / "cache"),
        outputs_dir=str(tmp_path / "outputs"),
        archive_dir=str(tmp_path / "outputs" / "archived_audio_clips"),
        training_dir=str(tmp_path / "training_runs"),
        reference_dir=str(tmp_path / "refs"),
    )
    cfg.ensure_dirs()

    vdir = Path(cfg.models_dir) / "demo_voice"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "TalkNetSpect.nemo").write_bytes(b"nemo")
    (vdir / "demo_voice_rvc.pth").write_bytes(b"pth")

    ref_wav = Path(cfg.reference_dir) / "ember.wav"
    t_arr = np.linspace(0.0, 0.5, 24000, endpoint=False, dtype=np.float32)
    sf.write(str(ref_wav), 0.25 * np.sin(2.0 * np.pi * 220.0 * t_arr), 48000)

    eng = ControllableTalkNet2(cfg)
    monkeypatch.setattr(sa, "_engine", eng)

    class _StubRVC:
        def convert(self, audio, sr, settings, locked_f0_hz=None, locked_f0_frame_rate=100.0):
            return np.asarray(audio, dtype=np.float32), 48000

    monkeypatch.setattr(eng, "load_voice", lambda *a, **k: (_ for _ in ()).throw(AssertionError("TalkNet should not load in Direct RVC mode")))
    monkeypatch.setattr(eng, "get_rvc_engine", lambda: _StubRVC())

    client = TestClient(sa.app)
    html = client.get("/").text
    assert "chk-direct-rvc" in html
    assert "tab-nextgen" not in html

    synth = client.post(
        "/api/synthesize",
        json={
            "voice_id": "demo_voice",
            "transcript": "",
            "reference_audio_path": str(ref_wav),
            "direct_rvc": True,
            "rvc": {"enabled": True},
            "output_format": "wav",
        },
    )
    assert synth.status_code == 200, synth.text
    sj = synth.json()
    assert sj["used_rvc"] is True
    assert "Direct RVC" in sj["arpa"]
    meta_p = Path(cfg.outputs_dir) / f"{sj['id']}.json"
    assert json.loads(meta_p.read_text(encoding="utf-8"))["settings"]["direct_rvc"] is True


def test_hybrid_consonant_blend_and_frozen_talknet_training(monkeypatch):
    import torch
    import torch.nn as nn
    from fastapi.testclient import TestClient
    import server.app as sa
    from talknet2.rvc.inference import RVCEngine, RVCSettings, _compute_consonant_blend_alpha
    from talknet2.training.talknet_trainer import TalkNetTrainConfig, _run_train_loop

    # 1. Config & payload defaults
    rvc_s = RVCSettings(enabled=True, consonant_clarity=0.75, ref_blend=0.10)
    assert rvc_s.consonant_clarity == 0.75 and rvc_s.ref_blend == 0.10
    rvc_p = sa.RVCPayload(enabled=True, consonant_clarity=0.75, ref_blend=0.10)
    assert rvc_p.consonant_clarity == 0.75 and rvc_p.ref_blend == 0.10

    tcfg = TalkNetTrainConfig(freeze_lower_blocks=5)
    assert tcfg.freeze_lower_blocks == 5
    sp = sa.StartTrainPayload(voice_name="demo", freeze_lower_blocks=5)
    assert sp.freeze_lower_blocks == 5

    # 2. Alpha mask math: unvoiced -> consonant_clarity, voiced center -> ref_blend
    f0_100 = np.concatenate([np.zeros(20), np.full(40, 220.0), np.zeros(20)]).astype(np.float32)
    alpha = _compute_consonant_blend_alpha(f0_100, target_len_50=40, consonant_clarity=0.80, ref_blend=0.10)
    assert alpha.shape == (40,)
    assert float(alpha[2]) > 0.79
    assert float(alpha[20]) < 0.11

    # 3. End-to-end RVCEngine._convert_single feature blending check (mocked modules)
    captured = {}

    class _StubCV:
        def extract_features(self, wav, sr, version="v2"):
            # TalkNet wav is zeros -> zeros; ref wav is ones -> ones
            val = 1.0 if float(np.mean(wav)) > 0.5 else 0.0
            return torch.full((1, 40, 768), val, dtype=torch.float32)

    class _StubRMVPE:
        def infer_from_audio_16k(self, wav, thred=0.03):
            return f0_100, None, None

    class _StubPE:
        def get_rmvpe(self):
            return _StubRMVPE()

    class _StubNetG:
        def infer(self, feats, p_len, pitch, pitchf, sid):
            captured["feats"] = feats.detach().cpu().numpy()
            return torch.zeros((1, 1, 16000), dtype=torch.float32)

    class _StubVM:
        sr = 48000
        version = "v2"
        index = None
        big_npy = None
        net_g = _StubNetG()

    eng = RVCEngine(device="cpu", pitch_extractor=_StubPE())
    eng.contentvec = _StubCV()
    audio_tn = np.zeros(12800, dtype=np.float32)
    audio_ref = np.ones(12800, dtype=np.float32)
    eng._convert_single(audio_tn, _StubVM(), rvc_s, locked_f0_hz=None, locked_f0_frame_rate=100.0, ref_16k=audio_ref)
    blended = captured["feats"][0, :, 0]  # upsampled 2x -> len 80
    assert float(blended[4]) > 0.70, f"Unvoiced consonant should use ref blend, got {blended[4]}"
    assert float(blended[40]) < 0.15, f"Voiced vowel center should stay mostly TalkNet, got {blended[40]}"

    # 4. Frozen modules stay in eval() during _run_train_loop while head stays trainable
    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen_bn = nn.BatchNorm1d(4)
            self.head = nn.Linear(4, 1)
            self.seen_frozen_training: list[bool] = []

        def forward(self, x):
            self.seen_frozen_training.append(bool(self.frozen_bn.training))
            return self.head(x).sum()

    from torch.utils.data import DataLoader, TensorDataset

    toy = _ToyModel()
    for p in toy.frozen_bn.parameters():
        p.requires_grad = False
    dl = DataLoader(TensorDataset(torch.ones(2, 4)), batch_size=2)
    _run_train_loop(
        toy,
        dl,
        epochs=2,
        lr=1e-3,
        min_lr=1e-4,
        device=torch.device("cpu"),
        step_fn=lambda m, b: m(b[0]),
        stage_name="Toy",
        progress_cb=None,
        cancel_event=None,
        frozen_modules=[toy.frozen_bn],
    )
    assert toy.seen_frozen_training and all(not flg for flg in toy.seen_frozen_training)

    # 5. UI markers
    html = TestClient(sa.app).get("/").text
    for marker in ("rng-rvc-cons", "rng-rvc-refblend", "train-freeze-blocks"):
        assert marker in html, f"Missing UI marker: {marker}"




"""Seed-VC V1 44.1 kHz F0 Singing inference and fine-tuning engine for ControllableTalkNet 2.0."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from talknet2.engines.runtime import (
    build_subprocess_env,
    ensure_engine_installed,
    run_streaming_subprocess,
)
from talknet2.training.dataset_prep import DatasetProject, _is_hallucination_text


@dataclass
class SeedVCSettings:
    auto_f0_adjust: bool = True
    diffusion_steps: int = 45
    inference_cfg_rate: float = 0.7
    length_adjust: float = 1.0
    semi_tone_shift: int = 0
    target_prompt_path: Optional[str] = None


_WORKER_SCRIPT = r'''
import json, os, sys, traceback
from pathlib import Path

repo_dir = sys.argv[1]
os.chdir(repo_dir)
sys.path.insert(0, repo_dir)
os.environ["HF_HUB_CACHE"] = "./checkpoints/hf_cache"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
import yaml

from hf_utils import load_custom_model_from_hf
from modules.commons import build_model, load_checkpoint, recursive_munch
from modules.audio import mel_spectrogram
from modules.campplus.DTDNN import CAMPPlus
from modules.bigvgan import bigvgan
from modules.rmvpe import RMVPE
from transformers import AutoFeatureExtractor, WhisperModel

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

_shared_loaded = False
_campplus = None
_rmvpe = None
_bigvgan = None
_whisper = None
_whisper_fe = None
_loaded_ckpt_key = None
_dit_model = None
_dit_cfg = None

def ensure_shared():
    global _shared_loaded, _campplus, _rmvpe, _bigvgan, _whisper, _whisper_fe
    if _shared_loaded:
        return
    camp_p = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None)
    _campplus = CAMPPlus(feat_dim=80, embedding_size=192)
    _campplus.load_state_dict(torch.load(camp_p, map_location="cpu"))
    _campplus.eval().to(device)

    rmvpe_p = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
    _rmvpe = RMVPE(rmvpe_p, is_half=False, device=device)

    _bigvgan = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_44khz_128band_512x", use_cuda_kernel=False)
    _bigvgan.remove_weight_norm()
    _bigvgan = _bigvgan.eval().to(device)

    _whisper = WhisperModel.from_pretrained("openai/whisper-small", torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device)
    del _whisper.decoder
    _whisper_fe = AutoFeatureExtractor.from_pretrained("openai/whisper-small")
    _shared_loaded = True

def get_dit(ckpt_path, cfg_path):
    global _loaded_ckpt_key, _dit_model, _dit_cfg
    ensure_shared()
    if not ckpt_path or not cfg_path:
        ckpt_path, cfg_path = load_custom_model_from_hf(
            "Plachta/Seed-VC",
            "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
            "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
        )
    key = f"{Path(ckpt_path).resolve()}|{Path(cfg_path).resolve()}"
    if _dit_model is not None and _loaded_ckpt_key == key:
        return _dit_model, _dit_cfg
    if _dit_model is not None:
        del _dit_model
        _dit_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cfg = yaml.safe_load(open(cfg_path, "r"))
    mp = recursive_munch(cfg["model_params"])
    mp.dit_type = "DiT"
    model = build_model(mp, stage="DiT")
    model, _, _, _ = load_checkpoint(model, None, ckpt_path, load_only_params=True, ignore_modules=[], is_distributed=False)
    for k in model:
        model[k].eval().to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
    _dit_model = model
    _dit_cfg = cfg
    _loaded_ckpt_key = key
    return _dit_model, _dit_cfg

def semantic_fn(waves_16k):
    ori_inputs = _whisper_fe([waves_16k.squeeze(0).cpu().numpy()], return_tensors="pt", return_attention_mask=True, sampling_rate=16000)
    ori_in = _whisper._mask_input_features(ori_inputs.input_features, attention_mask=ori_inputs.attention_mask).to(device)
    with torch.no_grad():
        out = _whisper.encoder(ori_in.to(_whisper.encoder.dtype), head_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True)
    S = out.last_hidden_state.to(torch.float32)
    return S[:, : waves_16k.size(-1) // 320 + 1]

def crossfade(c1, c2, ov):
    fo = np.cos(np.linspace(0, np.pi / 2, ov)) ** 2
    fi = np.cos(np.linspace(np.pi / 2, 0, ov)) ** 2
    if len(c2) < ov:
        c2[: len(c2)] = c2[: len(c2)] * fi[: len(c2)] + c1[-len(c2) :] * fo[: len(c2)]
    else:
        c2[:ov] = c2[:ov] * fi + c1[-ov:] * fo
    return c2

@torch.no_grad()
def convert(req):
    model, cfg = get_dit(req.get("ckpt_path"), req.get("cfg_path"))
    sr = int(cfg["preprocess_params"]["sr"])
    hop = int(cfg["preprocess_params"]["spect_params"]["hop_length"])
    sp = cfg["preprocess_params"]["spect_params"]
    mel_args = {
        "n_fft": sp["n_fft"],
        "win_size": sp["win_length"],
        "hop_size": sp["hop_length"],
        "num_mels": sp["n_mels"],
        "sampling_rate": sr,
        "fmin": sp["fmin"],
        "fmax": None if sp["fmax"] == "None" else sp["fmax"],
        "center": False,
    }
    to_mel = lambda x: mel_spectrogram(x, **mel_args)

    src_audio = librosa.load(req["source_wav"], sr=sr)[0]
    ref_audio = librosa.load(req["target_wav"], sr=sr)[0]
    ref_audio = ref_audio[: sr * 25]

    src_t = torch.tensor(src_audio).unsqueeze(0).float().to(device)
    ref_t = torch.tensor(ref_audio).unsqueeze(0).float().to(device)

    ref_16k = torchaudio.functional.resample(ref_t, sr, 16000)
    src_16k = torchaudio.functional.resample(src_t, sr, 16000)

    S_ori = semantic_fn(ref_16k)
    if src_16k.size(-1) <= 16000 * 30:
        S_alt = semantic_fn(src_16k)
    else:
        ov_sec = 5
        ov_len = 16000 * ov_sec
        ov_f = 50 * ov_sec
        chunks = []
        for pos in range(0, src_16k.size(-1), 16000 * 30 - ov_len):
            ch = src_16k[:, pos : pos + 16000 * 30]
            s_ch = semantic_fn(ch)
            if pos == 0:
                chunks.append(s_ch[:, :-ov_f])
            elif pos + 16000 * 30 >= src_16k.size(-1):
                chunks.append(s_ch[:, ov_f:])
            else:
                chunks.append(s_ch[:, ov_f:-ov_f])
        S_alt = torch.cat(chunks, dim=1)

    mel_src = to_mel(src_t.float())
    mel_ref = to_mel(ref_t.float())
    len_src = torch.LongTensor([int(mel_src.size(2) * float(req.get("length_adjust", 1.0)))]).to(device)
    len_ref = torch.LongTensor([mel_ref.size(2)]).to(device)

    feat_ref = kaldi.fbank(ref_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat_ref = feat_ref - feat_ref.mean(dim=0, keepdim=True)
    style_ref = _campplus(feat_ref.unsqueeze(0))

    f0_ori = _rmvpe.infer_from_audio(ref_16k[0].cpu().numpy(), thred=0.03)
    f0_alt = _rmvpe.infer_from_audio(src_16k[0].cpu().numpy(), thred=0.03)
    f0_ori = torch.from_numpy(f0_ori).to(device)[None]
    f0_alt = torch.from_numpy(f0_alt).to(device)[None]

    voiced_ori = f0_ori[f0_ori > 1]
    voiced_alt = f0_alt[f0_alt > 1]
    log_ori = torch.log(voiced_ori + 1e-5)
    log_alt = torch.log(voiced_alt + 1e-5)
    shifted_f0 = f0_alt.clone()
    if bool(req.get("auto_f0_adjust", True)) and voiced_ori.numel() > 0 and voiced_alt.numel() > 0:
        median_shift = torch.exp(log_ori.mean() - log_alt.mean())
        shifted_f0 = shifted_f0 * median_shift
    semi = float(req.get("semi_tone_shift", 0))
    if semi != 0:
        shifted_f0 = shifted_f0 * (2.0 ** (semi / 12.0))

    cond, _, _, _, _ = model.length_regulator(S_alt, ylens=len_src, n_quantizers=3, f0=shifted_f0)
    prompt_cond, _, _, _, _ = model.length_regulator(S_ori, ylens=len_ref, n_quantizers=3, f0=f0_ori)

    max_context_win = sr // hop * 30
    max_src_win = max_context_win - mel_ref.size(2)
    ov_frame = 16
    ov_wave = ov_frame * hop
    diff_steps = int(req.get("diffusion_steps", 45))
    cfg_rate = float(req.get("inference_cfg_rate", 0.7))

    processed = 0
    gen_chunks = []
    while processed < cond.size(1):
        chunk_c = cond[:, processed : processed + max_src_win]
        is_last = processed + max_src_win >= cond.size(1)
        cat_c = torch.cat([prompt_cond, chunk_c], dim=1)
        vc_mel = model.cfm.inference(
            cat_c,
            torch.LongTensor([cat_c.size(1)]).to(device),
            mel_ref,
            style_ref,
            None,
            diff_steps,
            inference_cfg_rate=cfg_rate,
        )
        vc_mel = vc_mel[:, :, mel_ref.size(-1) :]
        vc_w = _bigvgan(vc_mel.float()).squeeze(1)
        if processed == 0:
            if is_last:
                out_wave = vc_w[0].cpu().numpy()
                break
            gen_chunks.append(vc_w[0, :-ov_wave].cpu().numpy())
            prev = vc_w[0, -ov_wave:].cpu().numpy()
            processed += chunk_c.size(1) - ov_frame
        elif is_last:
            cf = crossfade(prev, vc_w[0].cpu().numpy(), ov_wave)
            gen_chunks.append(cf)
            out_wave = np.concatenate(gen_chunks)
            break
        else:
            cf = crossfade(prev, vc_w[0, :-ov_wave].cpu().numpy(), ov_wave)
            gen_chunks.append(cf)
            prev = vc_w[0, -ov_wave:].cpu().numpy()
            processed += chunk_c.size(1) - ov_frame

    sf.write(req["out_wav"], out_wave.astype(np.float32), sr, subtype="PCM_16")
    return sr, int(len(out_wave))

print(json.dumps({"ready": True}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        sr, n = convert(req)
        print(json.dumps({"ok": True, "sr": sr, "samples": n}), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{exc}\n{traceback.format_exc()}"}), flush=True)
'''


class SeedVCEngine:
    """Thread-safe lazy persistent worker for fine-tuned Seed-VC V1 44.1 kHz F0 Singing conversion."""

    def __init__(self, device: torch.device | str, cache_dir: str | Path):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.cache_dir = Path(cache_dir)
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._worker_file: Optional[Path] = None

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        py, repo = ensure_engine_installed("seedvc", self.cache_dir)
        wdir = self.cache_dir / "engines" / "workers"
        wdir.mkdir(parents=True, exist_ok=True)
        self._worker_file = wdir / "seedvc_v1_worker.py"
        self._worker_file.write_text(_WORKER_SCRIPT, encoding="utf-8")
        env = build_subprocess_env(self.device)
        self._proc = subprocess.Popen(
            [str(py), str(self._worker_file), str(repo)],
            cwd=str(repo),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert self._proc.stdout is not None
        for raw in self._proc.stdout:
            s = raw.strip()
            if s.startswith("{"):
                msg = json.loads(s)
                if msg.get("ready"):
                    return self._proc
        raise RuntimeError("Seed-VC V1 worker exited before signaling ready.")

    def unload(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin and self._proc.poll() is None:
                        self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                        self._proc.stdin.flush()
                    self._proc.wait(timeout=3)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None

    def convert(
        self,
        source_wav: str | Path,
        target_wav: str | Path,
        settings: SeedVCSettings,
        ckpt_path: Optional[str | Path] = None,
        cfg_path: Optional[str | Path] = None,
    ) -> tuple[np.ndarray, int]:
        if not source_wav or not Path(source_wav).exists():
            raise ValueError("Seed-VC V1 44 kHz F0 requires a valid Reference Audio file.")
        if not target_wav or not Path(target_wav).exists():
            raise ValueError("Seed-VC V1 requires a target voice prompt WAV (train Seed-VC V1 on this voice or provide a prompt).")

        with self._lock:
            proc = self._ensure_worker()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                out_wav = tf.name
            try:
                payload = {
                    "source_wav": str(Path(source_wav).resolve()),
                    "target_wav": str(Path(target_wav).resolve()),
                    "ckpt_path": str(Path(ckpt_path).resolve()) if ckpt_path else None,
                    "cfg_path": str(Path(cfg_path).resolve()) if cfg_path else None,
                    "auto_f0_adjust": bool(settings.auto_f0_adjust),
                    "diffusion_steps": int(settings.diffusion_steps),
                    "inference_cfg_rate": float(settings.inference_cfg_rate),
                    "length_adjust": float(settings.length_adjust),
                    "semi_tone_shift": int(settings.semi_tone_shift),
                    "out_wav": out_wav,
                }
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()

                resp = None
                for raw in proc.stdout:
                    s = raw.strip()
                    if s.startswith("{"):
                        resp = json.loads(s)
                        break
                if resp is None:
                    self.unload()
                    raise RuntimeError("Seed-VC V1 worker crashed during conversion.")
                if not resp.get("ok"):
                    raise RuntimeError(f"Seed-VC V1 conversion error: {resp.get('error')}")
                audio, sr = sf.read(out_wav, dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                return audio.astype(np.float32), int(sr)
            finally:
                try:
                    os.unlink(out_wav)
                except OSError:
                    pass


def _resample_44k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == 44100:
        return audio.astype(np.float32)
    g = gcd(orig_sr, 44100)
    out = resample_poly(audio, 44100 // g, orig_sr // g).astype(np.float32)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.96:
        out = out * (0.96 / peak)
    return out


def build_super_prompt(wav_paths: list[Path], out_path: Path, max_sec: float = 23.0) -> Path:
    """Concatenate the cleanest dynamic voice clips up to ~23s at 44.1 kHz mono for Seed-VC conditioning."""
    sr = 44100
    pause = np.zeros(int(0.14 * sr), dtype=np.float32)
    scored: list[tuple[float, np.ndarray]] = []
    for p in wav_paths:
        try:
            w, s = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            w = _resample_44k(w, s)
            dur = len(w) / float(sr)
            if dur < 2.2 or dur > 9.5:
                continue
            peak = max(float(np.max(np.abs(w))), 1e-6)
            idx = np.where(np.abs(w) > peak * (10.0 ** (-34.0 / 20.0)))[0]
            if len(idx) > 0:
                w = w[max(0, int(idx[0]) - int(0.06 * sr)) : min(len(w), int(idx[-1]) + int(0.06 * sr))]
            rms = float(np.sqrt(np.mean(w * w) + 1e-9))
            scored.append((rms * min(dur, 7.0), np.clip(w * (0.12 / rms), -0.95, 0.95).astype(np.float32)))
        except Exception:
            continue
    scored.sort(key=lambda x: x[0], reverse=True)
    parts: list[np.ndarray] = []
    total = 0.0
    for _, w in scored:
        d = len(w) / float(sr)
        if total + d > max_sec and parts:
            continue
        parts.append(w)
        parts.append(pause)
        total += d + 0.14
        if total >= max_sec - 2.0:
            break
    if not parts:
        raise ValueError("No valid audio clips available to build Seed-VC super-prompt.")
    joined = np.concatenate(parts[:-1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), joined, sr, subtype="PCM_16")
    return out_path


def train_seedvc_v1_f0(
    project: DatasetProject,
    voice_name: str,
    output_models_dir: Path,
    device: torch.device,
    cache_dir: Path,
    max_steps: int = 1200,
    resume_ckpt: Optional[Path] = None,
    progress_cb: Optional[Callable[[str, float, str, Optional[dict[str, Any]]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stop_early_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Fine-tune Seed-VC V1 44.1 kHz F0 Singing DiT on a DatasetProject and install into models/<slug>/seedvc_v1_f0/."""
    def emit(stage: str, pct: float, msg: str, metrics: Optional[dict[str, Any]] = None) -> None:
        if progress_cb:
            try:
                progress_cb(stage, pct, msg, metrics)
            except TypeError:
                progress_cb(stage, pct, msg)

    emit("seedvc_setup", 0.02, "Checking isolated Seed-VC V1 44 kHz F0 environment...")
    py, repo = ensure_engine_installed("seedvc", cache_dir)

    clips = project.load_clips()
    wav_sources: list[Path] = []
    if clips:
        for c in clips:
            if not c.enabled or (c.text and _is_hallucination_text(c.text)):
                continue
            p = project.wavs_48k / c.filename
            if not p.exists():
                p = project.wavs_22k / c.filename
            if p.exists():
                wav_sources.append(p)
    if not wav_sources:
        wav_sources = sorted(project.wavs_48k.glob("*.wav")) or sorted(project.wavs_22k.glob("*.wav"))
    if len(wav_sources) < 3:
        raise ValueError(f"Seed-VC V1 F0 training needs at least 3 sliced audio clips (found {len(wav_sources)}).")

    work_dir = project.root / "seedvc_v1_f0_run"
    wav44_dir = work_dir / "wavs_44k"
    wav44_dir.mkdir(parents=True, exist_ok=True)
    emit("seedvc_prep", 0.08, f"Preparing {len(wav_sources)} 44.1 kHz mono clips + 22s super-prompt...")
    clean_44k: list[Path] = []
    for p in wav_sources:
        w, s = sf.read(str(p), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        w44 = _resample_44k(w, s)
        dur = len(w44) / 44100.0
        if dur < 1.1 or dur > 28.0:
            continue
        dst = wav44_dir / p.name
        sf.write(str(dst), w44, 44100, subtype="PCM_16")
        clean_44k.append(dst)

    if not clean_44k:
        raise ValueError("No valid 1.1s-28s clips found for Seed-VC V1 F0 training.")

    super_prompt = build_super_prompt(clean_44k, work_dir / "target_prompt.wav", max_sec=23.0)
    run_name = f"ctn2_{project.slug}_v1_f0"
    cfg_rel = "configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
    save_every = min(300, max(100, max_steps // 4))

    cmd = [
        str(py),
        str(repo / "train.py"),
        "--config", cfg_rel,
        "--dataset-dir", str(wav44_dir),
        "--run-name", run_name,
        "--batch-size", "1",
        "--max-steps", str(int(max_steps)),
        "--save-every", str(int(save_every)),
        "--num-workers", "0",
        "--gpu", "0",
    ]
    if resume_ckpt is not None and resume_ckpt.exists():
        cmd.extend(["--pretrained-ckpt", str(resume_ckpt)])

    emit("seedvc_train", 0.14, f"Fine-tuning Seed-VC V1 44 kHz F0 ({max_steps} steps)...")
    step_re = re.compile(r"epoch\s+(\d+),\s+step\s+(\d+),\s+loss:\s+([0-9.]+)")
    best_loss = float("inf")
    best_step = 0

    def on_line(line: str) -> None:
        nonlocal best_loss, best_step
        m = step_re.search(line)
        if m:
            st = int(m.group(2))
            loss_v = float(m.group(3))
            if loss_v < best_loss:
                best_loss = loss_v
                best_step = st
            pct = 0.14 + 0.80 * min(1.0, st / max(1, max_steps))
            emit(
                "seedvc_train",
                pct,
                f"Seed-VC V1 F0 step {st}/{max_steps} | loss={loss_v:.4f}",
                {
                    "stage": "seedvc_train",
                    "epoch": st,
                    "total_epochs": max_steps,
                    "loss": loss_v,
                    "best_loss": best_loss,
                    "best_epoch": best_step,
                },
            )

    env = build_subprocess_env(device)
    run_streaming_subprocess(
        cmd,
        cwd=repo,
        env=env,
        on_line=on_line,
        cancel_event=cancel_event,
        stop_early_event=stop_early_event,
        graceful_signal_on_stop_early=True,
    )

    seed_run_dir = repo / "runs" / run_name
    final_ckpt = seed_run_dir / "ft_model.pth"
    if not final_ckpt.exists():
        cands = sorted(seed_run_dir.glob("DiT_epoch_*_step_*.pth"))
        if not cands:
            raise RuntimeError(f"Seed-VC V1 training produced no checkpoint in {seed_run_dir}.")
        final_ckpt = cands[-1]

    voice_dir = output_models_dir / project.slug
    dest_dir = voice_dir / "seedvc_v1_f0"
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final_ckpt, dest_dir / "ft_model.pth")
    shutil.copy2(repo / cfg_rel, dest_dir / "config.yml")
    shutil.copy2(super_prompt, dest_dir / "target_prompt.wav")
    (dest_dir / "meta.json").write_text(
        json.dumps(
            {
                "voice_name": voice_name,
                "steps": int(max_steps),
                "sample_rate": 44100,
                "f0_condition": True,
                "target_prompt": "target_prompt.wav",
                "best_loss": None if best_loss == float("inf") else round(best_loss, 4),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    meta_p = voice_dir / "talknet2_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    meta.setdefault("name", voice_name)
    meta["has_seedvc_v1_f0"] = True
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    emit("seedvc_done", 1.0, f"Seed-VC V1 44 kHz F0 saved to {dest_dir}.")
    return {
        "voice_id": project.slug,
        "voice_name": voice_name,
        "seedvc_v1_f0": str(dest_dir),
        "sample_rate": 44100,
    }

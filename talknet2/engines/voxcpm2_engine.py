"""VoxCPM2 48 kHz LoRA inference and fine-tuning engine for ControllableTalkNet 2.0."""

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
class VoxCPM2Settings:
    mode: str = "prompt_lora"  # prompt_lora | style_lora | pure_lora | singing_prompt | ref_clone | zero_shot
    style_prompt: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 25
    seed: int = -1  # -1 = random
    max_len: int = 2048
    prompt_wav_path: Optional[str] = None
    prompt_text: Optional[str] = None
    reference_wav_path: Optional[str] = None


_WORKER_SCRIPT = r'''
import json, os, sys, traceback
from pathlib import Path

repo_dir = sys.argv[1]
sys.path.insert(0, str(Path(repo_dir) / "src"))

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from voxcpm.core import VoxCPM

_base_local = None
_loaded_key = None
_model = None

def get_model(lora_dir):
    global _base_local, _loaded_key, _model
    if _base_local is None:
        _base_local = snapshot_download("openbmb/VoxCPM2")
    key = str(Path(lora_dir).resolve()) if lora_dir else "__ZERO_SHOT__"
    if _model is not None and _loaded_key == key:
        return _model
    if _model is not None:
        del _model
        _model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    _model = VoxCPM.from_pretrained(
        hf_model_id=_base_local,
        load_denoiser=False,
        optimize=False,
        device=dev,
        lora_weights_path=lora_dir if lora_dir else None,
    )
    _loaded_key = key
    return _model

print(json.dumps({"ready": True}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        model = get_model(req.get("lora_dir"))
        seed = req.get("seed")
        if seed is not None and int(seed) < 0:
            seed = None
        wav = model.generate(
            text=req["text"],
            prompt_wav_path=req.get("prompt_wav_path") or None,
            prompt_text=req.get("prompt_text") or None,
            reference_wav_path=req.get("reference_wav_path") or None,
            cfg_value=float(req.get("cfg_value", 2.0)),
            inference_timesteps=int(req.get("inference_timesteps", 25)),
            max_len=int(req.get("max_len", 2048)),
            denoise=False,
            seed=int(seed) if seed is not None else None,
        )
        sr = int(model.tts_model.sample_rate)
        sf.write(req["out_wav"], wav, sr, subtype="PCM_16")
        print(json.dumps({"ok": True, "sr": sr, "samples": int(len(wav))}), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{exc}\n{traceback.format_exc()}"}), flush=True)
'''


class VoxCPM2Engine:
    """Thread-safe lazy persistent worker for native 48 kHz VoxCPM2 LoRA synthesis."""

    def __init__(self, device: torch.device | str, cache_dir: str | Path):
        self.device = torch.device(device) if isinstance(device, str) else device
        self.cache_dir = Path(cache_dir)
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._worker_file: Optional[Path] = None

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        py, repo = ensure_engine_installed("voxcpm", self.cache_dir)
        wdir = self.cache_dir / "engines" / "workers"
        wdir.mkdir(parents=True, exist_ok=True)
        self._worker_file = wdir / "voxcpm2_worker.py"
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
        raise RuntimeError("VoxCPM2 worker exited before signaling ready.")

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

    def synthesize(
        self,
        text: str,
        settings: VoxCPM2Settings,
        lora_dir: Optional[str | Path] = None,
        default_prompt_wav: Optional[str | Path] = None,
        default_prompt_text: Optional[str] = None,
        singing_prompt_wav: Optional[str | Path] = None,
        singing_prompt_text: Optional[str] = None,
        reference_audio_path: Optional[str | Path] = None,
    ) -> tuple[np.ndarray, int]:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Transcript cannot be empty for VoxCPM2.")

        style = (settings.style_prompt or "").strip()
        if style:
            if not (style.startswith("(") and style.endswith(")")):
                style = f"({style})"
            full_text = f"{style}{clean_text}" if not clean_text.startswith("(") else clean_text
        else:
            full_text = clean_text

        mode = (settings.mode or "prompt_lora").strip().lower()
        use_lora = None if mode == "zero_shot" else (str(lora_dir) if lora_dir else None)

        prompt_wav: Optional[str] = None
        prompt_txt: Optional[str] = None
        ref_wav: Optional[str] = None

        if mode == "prompt_lora":
            prompt_wav = settings.prompt_wav_path or (str(default_prompt_wav) if default_prompt_wav else None)
            prompt_txt = settings.prompt_text or default_prompt_text
            if prompt_wav and not prompt_txt:
                ref_wav = prompt_wav
                prompt_wav = None
        elif mode == "singing_prompt":
            prompt_wav = settings.prompt_wav_path or (str(singing_prompt_wav) if singing_prompt_wav else None)
            prompt_txt = settings.prompt_text or singing_prompt_text
            if not style and not clean_text.startswith("("):
                full_text = f"(singing, powerful belted melodic pop female vocals){clean_text}"
            if prompt_wav and not prompt_txt:
                ref_wav = prompt_wav
                prompt_wav = None
        elif mode == "ref_clone":
            ref_wav = settings.reference_wav_path or (str(reference_audio_path) if reference_audio_path else None)
            if not ref_wav and default_prompt_wav:
                ref_wav = str(default_prompt_wav)
        elif mode == "zero_shot":
            ref_wav = settings.reference_wav_path or (str(reference_audio_path) if reference_audio_path else None)
            if not ref_wav and default_prompt_wav:
                ref_wav = str(default_prompt_wav)
        elif mode in ("pure_lora", "style_lora"):
            pass

        with self._lock:
            proc = self._ensure_worker()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                out_wav = tf.name
            try:
                payload = {
                    "lora_dir": use_lora,
                    "text": full_text,
                    "prompt_wav_path": prompt_wav,
                    "prompt_text": prompt_txt,
                    "reference_wav_path": ref_wav,
                    "cfg_value": float(settings.cfg_value),
                    "inference_timesteps": int(settings.inference_timesteps),
                    "max_len": int(settings.max_len),
                    "seed": int(settings.seed),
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
                    raise RuntimeError("VoxCPM2 worker crashed during synthesis.")
                if not resp.get("ok"):
                    raise RuntimeError(f"VoxCPM2 synthesis error: {resp.get('error')}")
                audio, sr = sf.read(out_wav, dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                return audio.astype(np.float32), int(sr)
            finally:
                try:
                    os.unlink(out_wav)
                except OSError:
                    pass


def _resample_poly_safe(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    g = gcd(orig_sr, target_sr)
    out = resample_poly(audio, target_sr // g, orig_sr // g).astype(np.float32)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.96:
        out = out * (0.96 / peak)
    return out


def _trim_and_norm(audio: np.ndarray, sr: int, top_db: float = 34.0, pad_sec: float = 0.08, target_rms: float = 0.11) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    peak = max(float(np.max(np.abs(audio))), 1e-6)
    thresh = (10.0 ** (-top_db / 20.0)) * peak
    idx = np.where(np.abs(audio) > thresh)[0]
    if len(idx) > 0:
        pad = int(pad_sec * sr)
        audio = audio[max(0, int(idx[0]) - pad) : min(len(audio), int(idx[-1]) + pad)]
    rms = float(np.sqrt(np.mean(audio * audio) + 1e-9))
    gain = min(target_rms / rms, 0.95 / max(float(np.max(np.abs(audio))), 1e-6))
    return np.clip(audio * gain, -0.95, 0.95).astype(np.float32)


def _auto_emotion_tag(text: str, rms_raw: float) -> str:
    tl = text.lower()
    if any(w in tl for w in ("shut up", "damn", "hell", "stupid", "stop being", "get a life")):
        return "(angry, scolding, sassy voice)"
    if any(w in tl for w in ("cry", "never cared", "argument", "broken", "sorry", "sad")):
        return "(emotional, upset, dramatic voice)"
    if any(w in tl for w in ("epic", "awesome", "amazing", "love", "excited", "yes!", "let's go")):
        return "(excited, energetic, expressive voice)"
    if "?" in text:
        return "(curious, expressive, questioning voice)"
    if rms_raw > 0.14:
        return "(confident, assertive, energetic voice)"
    return "(natural, expressive, conversational voice)"


def train_voxcpm2_lora(
    project: DatasetProject,
    voice_name: str,
    output_models_dir: Path,
    device: torch.device,
    cache_dir: Path,
    rank: int = 64,
    max_steps: int = 500,
    learning_rate: float = 6e-5,
    auto_emotion_tags: bool = True,
    extra_singing_manifest: Optional[list[dict[str, Any]]] = None,
    progress_cb: Optional[Callable[[str, float, str, Optional[dict[str, Any]]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stop_early_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Fine-tune a native 48 kHz VoxCPM2 LoRA adapter on a prepared DatasetProject."""
    def emit(stage: str, pct: float, msg: str, metrics: Optional[dict[str, Any]] = None) -> None:
        if progress_cb:
            try:
                progress_cb(stage, pct, msg, metrics)
            except TypeError:
                progress_cb(stage, pct, msg)

    emit("voxcpm2_setup", 0.02, "Checking isolated VoxCPM2 environment...")
    py, repo = ensure_engine_installed("voxcpm", cache_dir)

    clips = [c for c in project.load_clips() if c.enabled and c.text and c.text.strip() and not _is_hallucination_text(c.text)]
    if len(clips) < 5:
        raise ValueError(f"VoxCPM2 LoRA needs at least 5 clean transcribed clips (found {len(clips)}).")

    work_dir = project.root / "voxcpm2_lora_run"
    wav16_dir = work_dir / "wavs_16k"
    wav48_dir = work_dir / "wavs_48k"
    ckpt_dir = work_dir / "checkpoints"
    tb_dir = work_dir / "logs"
    for d in (wav16_dir, wav48_dir, ckpt_dir, tb_dir):
        d.mkdir(parents=True, exist_ok=True)

    emit("voxcpm2_prep", 0.08, f"Cleaning, trimming, and preparing {len(clips)} clips for VoxCPM2...")
    records: list[dict[str, Any]] = []
    for c in clips:
        src = project.wavs_48k / c.filename
        if not src.exists():
            src = project.wavs_22k / c.filename
        if not src.exists():
            continue
        raw, sr = sf.read(str(src), dtype="float32")
        if raw.ndim > 1:
            raw = raw.mean(axis=1)
        rms_raw = float(np.sqrt(np.mean(raw * raw) + 1e-9))
        clean = _trim_and_norm(raw, sr)
        dur = len(clean) / float(sr)
        if dur < 0.7 or dur > 18.0:
            continue
        w48 = _resample_poly_safe(clean, sr, 48000)
        w16 = _resample_poly_safe(clean, sr, 16000)
        p48 = wav48_dir / c.filename
        p16 = wav16_dir / c.filename
        sf.write(str(p48), w48, 48000, subtype="PCM_16")
        sf.write(str(p16), w16, 16000, subtype="PCM_16")
        txt = c.text.strip()
        records.append(
            {
                "id": c.id,
                "audio_16k": str(p16.resolve()),
                "audio_48k": str(p48.resolve()),
                "text": txt,
                "tagged_text": f"{_auto_emotion_tag(txt, rms_raw)}{txt}",
                "duration": round(dur, 3),
                "rms_raw": rms_raw,
            }
        )

    if len(records) < 5:
        raise ValueError("Not enough valid audio clips after trimming/filtering.")

    # Pick a clean 4-8s expressive clip as the voice's default prompt
    prompt_cands = [r for r in records if 3.5 <= r["duration"] <= 8.5] or records
    best_prompt = max(prompt_cands, key=lambda r: (r["rms_raw"], r["duration"]))

    # Hold out ~10% (min 2, max 8) for validation loss tracking
    val_step = max(4, len(records) // min(8, max(2, len(records) // 10)))
    val_idxs = set(range(val_step - 1, len(records), val_step)) if len(records) >= 12 else set()
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        if i in val_idxs:
            val_rows.append({"audio": r["audio_16k"], "text": r["text"], "duration": r["duration"]})
        else:
            train_rows.append({"audio": r["audio_16k"], "text": r["text"], "duration": r["duration"]})
            if auto_emotion_tags:
                train_rows.append({"audio": r["audio_16k"], "text": r["tagged_text"], "duration": r["duration"]})

    if extra_singing_manifest:
        for srec in extra_singing_manifest:
            train_rows.append(srec)
            train_rows.append(srec)

    train_jsonl = work_dir / "train.jsonl"
    val_jsonl = work_dir / "val.jsonl"
    train_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    if val_rows:
        val_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    # Resolve base model local path inside engine venv
    env = build_subprocess_env(device)
    res_path = subprocess.run(
        [str(py), "-c", "from huggingface_hub import snapshot_download; print(snapshot_download('openbmb/VoxCPM2'))"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    vox_local = res_path.stdout.strip().splitlines()[-1].strip()

    save_every = min(100, max(50, max_steps // 5))
    cfg_yaml = work_dir / "voxcpm2_lora.yaml"
    cfg_yaml.write_text(
        f"""pretrained_path: {Path(vox_local).as_posix()}
train_manifest: {train_jsonl.as_posix()}
val_manifest: {val_jsonl.as_posix() if val_rows else 'null'}
sample_rate: 16000
out_sample_rate: 48000
batch_size: 1
grad_accum_steps: 4
num_workers: 0
preprocessing_num_workers: 1
num_iters: {int(max_steps)}
log_interval: 10
valid_interval: {save_every}
save_interval: {save_every}
learning_rate: {float(learning_rate)}
weight_decay: 0.01
warmup_steps: {min(40, max(10, max_steps // 10))}
max_steps: {int(max_steps)}
max_batch_tokens: 4096
max_grad_norm: 1.0
save_path: {ckpt_dir.as_posix()}
tensorboard: {tb_dir.as_posix()}
lambdas:
  loss/diff: 1.0
  loss/stop: 1.0
lora:
  enable_lm: true
  enable_dit: true
  enable_proj: false
  r: {int(rank)}
  alpha: {int(rank)}
  dropout: 0.05
""",
        encoding="utf-8",
    )

    emit("voxcpm2_train", 0.15, f"Training VoxCPM2 LoRA (r={rank}, {max_steps} steps, native 48 kHz)...")
    step_re = re.compile(r"\[train\]\s+step\s+(\d+):\s+loss/diff:\s+([0-9.]+).*lr:\s+([0-9.eE+-]+)")
    val_re = re.compile(r"\[val\]\s+step\s+(\d+).*loss/diff:\s+([0-9.]+)")
    best_val_loss = float("inf")
    best_val_step = 0

    def on_line(line: str) -> None:
        nonlocal best_val_loss, best_val_step
        m = step_re.search(line)
        if m:
            st = int(m.group(1))
            loss_v = float(m.group(2))
            lr_v = float(m.group(3))
            pct = 0.15 + 0.78 * min(1.0, st / max(1, max_steps))
            emit(
                "voxcpm2_train",
                pct,
                f"VoxCPM2 LoRA step {st}/{max_steps} | loss/diff={loss_v:.4f}",
                {
                    "stage": "voxcpm2_train",
                    "epoch": st,
                    "total_epochs": max_steps,
                    "loss": loss_v,
                    "lr": lr_v,
                    "best_loss": best_val_loss if best_val_loss < float("inf") else loss_v,
                    "best_epoch": best_val_step if best_val_step > 0 else st,
                },
            )
            return
        mv = val_re.search(line)
        if mv:
            st = int(mv.group(1))
            vl = float(mv.group(2))
            if vl < best_val_loss:
                best_val_loss = vl
                best_val_step = st
            emit(
                "voxcpm2_train",
                0.15 + 0.78 * min(1.0, st / max(1, max_steps)),
                f"VoxCPM2 LoRA val step {st}: val_loss={vl:.4f} (best {best_val_loss:.4f} @ {best_val_step})",
                {
                    "stage": "voxcpm2_train",
                    "epoch": st,
                    "total_epochs": max_steps,
                    "loss": vl,
                    "val_loss": vl,
                    "best_loss": best_val_loss,
                    "best_epoch": best_val_step,
                },
            )

    run_streaming_subprocess(
        [str(py), str(repo / "scripts" / "train_voxcpm_finetune.py"), "--config_path", str(cfg_yaml)],
        cwd=repo,
        env=env,
        on_line=on_line,
        cancel_event=cancel_event,
        stop_early_event=stop_early_event,
        graceful_signal_on_stop_early=True,
    )

    # Select best checkpoint (lowest val loss if saved, otherwise latest non-zero step)
    step_dirs = sorted([p for p in ckpt_dir.glob("step_*") if p.is_dir() and p.name != "step_0000000"])
    if not step_dirs:
        raise RuntimeError(f"VoxCPM2 training produced no saved LoRA checkpoints in {ckpt_dir}.")
    chosen = step_dirs[-1]
    if best_val_step > 0:
        cand = ckpt_dir / f"step_{best_val_step:07d}"
        if cand.exists():
            chosen = cand

    voice_dir = output_models_dir / project.slug
    dest_lora = voice_dir / "voxcpm2_lora"
    voice_dir.mkdir(parents=True, exist_ok=True)
    if dest_lora.exists():
        shutil.rmtree(dest_lora)
    shutil.copytree(chosen, dest_lora)
    shutil.copy2(best_prompt["audio_48k"], dest_lora / "default_prompt.wav")
    (dest_lora / "default_prompt.txt").write_text(best_prompt["text"], encoding="utf-8")
    (dest_lora / "meta.json").write_text(
        json.dumps(
            {
                "voice_name": voice_name,
                "rank": int(rank),
                "max_steps": int(max_steps),
                "chosen_checkpoint": chosen.name,
                "best_val_loss": None if best_val_loss == float("inf") else round(best_val_loss, 4),
                "auto_emotion_tags": bool(auto_emotion_tags),
                "sample_rate": 48000,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Ensure talknet2_meta.json records friendly name
    meta_p = voice_dir / "talknet2_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    meta.setdefault("name", voice_name)
    meta["has_voxcpm2_lora"] = True
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    emit("voxcpm2_done", 1.0, f"VoxCPM2 LoRA saved to {dest_lora} ({chosen.name}).")
    return {
        "voice_id": project.slug,
        "voice_name": voice_name,
        "voxcpm2_lora": str(dest_lora),
        "sample_rate": 48000,
    }

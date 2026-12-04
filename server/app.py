"""FastAPI backend & REST API for ControllableTalkNet 2.0."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from talknet2.audio.autotune import NOTE_NAMES, SCALES, AutotuneSettings, autotune_f0_contour
from talknet2.audio.io import load_audio, save_audio_bytes
from talknet2.config import ROOT_DIR, AppConfig
from talknet2.device import empty_cache, get_system_info, select_device
from talknet2.engines import SeedVCSettings, VoxCPM2Settings, engine_status
from talknet2.pipeline import ControllableTalkNet2, SynthesisRequest
from talknet2.rvc.inference import RVCSettings
from talknet2.rvc.trainer import list_rvc_pretrains
from talknet2.training.dataset_prep import DatasetClip, DatasetProject
from talknet2.training.jobs import TrainingJobManager
from talknet2.training.talknet_trainer import (
    PRESETS,
    TalkNetTrainConfig,
    auto_prepare_and_train,
    get_project_resume_info,
    resume_voice_training,
    train_voice_pipeline,
)

# Global engine & job manager (lazy-initialized on first request / startup)
_engine: Optional[ControllableTalkNet2] = None
_jobs = TrainingJobManager()


def get_engine() -> ControllableTalkNet2:
    global _engine
    if _engine is None:
        _engine = ControllableTalkNet2(AppConfig.load())
    return _engine


app = FastAPI(title="ControllableTalkNet 2.0", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIR = ROOT_DIR / "web"
ASSETS_DIR = ROOT_DIR / "assets"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.get("/")
def index():
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        return JSONResponse({"status": "ok", "message": "ControllableTalkNet 2.0 API running (web UI missing)"})
    return FileResponse(str(idx))


# ---------------------------------------------------------------------------
# System & Config
# ---------------------------------------------------------------------------


def _resolved_train_device(eng: ControllableTalkNet2, override: Optional[str] = None):
    pref = (override or eng.config.train_device or "same").strip()
    if not pref or pref == "same":
        return eng.device
    return select_device(pref)


def _system_payload(eng: ControllableTalkNet2) -> dict[str, Any]:
    sys_info = eng.system_info()
    tdev = _resolved_train_device(eng)
    t_info = sys_info if tdev == eng.device else get_system_info(tdev)
    sys_info["resolved_train_device"] = str(tdev)
    sys_info["resolved_train_name"] = t_info.get("active_name", str(tdev))
    return {
        "system": sys_info,
        "train_device_info": t_info,
        "config": asdict(eng.config),
        "scales": list(SCALES.keys()),
        "keys": ["auto", *NOTE_NAMES],
        "presets": PRESETS,
        "rvc_pretrains": list_rvc_pretrains(),
        "engines": engine_status(eng.config.cache_dir),
    }


@app.get("/api/system")
def api_system():
    return _system_payload(get_engine())


class ConfigUpdate(BaseModel):
    device: Optional[str] = None
    train_device: Optional[str] = None
    extra_model_dirs: Optional[list[str]] = None
    default_pitch_extractor: Optional[str] = None
    use_onnx_inference: Optional[bool] = None
    whisper_model: Optional[str] = None
    lru_voice_cache_size: Optional[int] = None


@app.post("/api/system/config")
def api_update_config(body: ConfigUpdate):
    global _engine
    eng = get_engine()
    changed_device = body.device is not None and body.device != eng.config.device
    changed_whisper = body.whisper_model is not None and body.whisper_model != eng.config.whisper_model
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(eng.config, k, v)
    eng.config.save()
    if changed_device:
        eng.unload_aux_engines()
        _engine = ControllableTalkNet2(eng.config)
        eng = _engine
    elif changed_whisper:
        eng._whisper = None
        empty_cache(eng.device)
    payload = _system_payload(eng)
    return {"status": "saved", **payload}


# ---------------------------------------------------------------------------
# Voices & RVC Models
# ---------------------------------------------------------------------------


@app.get("/api/voices")
def api_voices(include_remote: bool = False):
    eng = get_engine()
    voices = [eng.models.to_dict(v) for v in eng.models.list_voices(include_remote_legacy=include_remote)]
    return {"voices": voices}


@app.post("/api/voices/{voice_id}/preload")
def api_preload_voice(voice_id: str):
    eng = get_engine()
    try:
        b = eng.load_voice(voice_id)
        return {
            "status": "loaded",
            "voice_id": voice_id,
            "name": b.info.name,
            "is_singing": b.info.is_singing,
            "sample_rate": b.info.sample_rate,
            "vocoder_type": b.info.vocoder_type,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class VoiceMetaUpdate(BaseModel):
    name: Optional[str] = None
    notes: Optional[str] = None
    default_pitch_shift: Optional[int] = None
    rvc_model: Optional[str] = None
    rvc_index: Optional[str] = None
    tags: Optional[list[str]] = None


@app.post("/api/voices/{voice_id}/meta")
def api_update_voice_meta(voice_id: str, body: VoiceMetaUpdate):
    eng = get_engine()
    try:
        updated = eng.models.save_voice_meta(voice_id, body.model_dump(exclude_none=True))
        return {"voice": eng.models.to_dict(updated)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/voices/import")
async def api_import_voice(name: str = Form(...), file: UploadFile = File(...)):
    eng = get_engine()
    try:
        data = await file.read()
        info = eng.models.import_voice_zip(data, name)
        return {"voice": eng.models.to_dict(info)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/voices/{voice_id}")
def api_delete_voice(voice_id: str):
    eng = get_engine()
    eng.invalidate_voice_cache(voice_id)
    try:
        removed = eng.models.delete_voice(voice_id)
        return {"deleted": True, "path": removed}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/rvc/models")
def api_rvc_models():
    return {"models": get_engine().models.list_rvc_models()}


@app.delete("/api/rvc/models")
def api_delete_rvc_model(path: str = Query(...)):
    eng = get_engine()
    try:
        removed = eng.models.delete_rvc_model(path)
        return {"deleted": True, "path": removed}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/rvc/upload")
async def api_rvc_upload(file: UploadFile = File(...)):
    eng = get_engine()
    fname = Path(file.filename or "model.pth").name
    if not fname.lower().endswith((".pth", ".index")):
        raise HTTPException(status_code=400, detail="Only .pth and .index RVC files are supported.")
    dest = Path(eng.config.rvc_models_dir) / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(await file.read())
    return {"path": str(dest), "models": eng.models.list_rvc_models()}


# ---------------------------------------------------------------------------
# Reference Audio, Pitch Editor & Whisper Auto-Transcribe
# ---------------------------------------------------------------------------


@app.get("/api/references")
def api_list_references():
    eng = get_engine()
    exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".webm"}
    ref_dir = Path(eng.config.reference_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for p in sorted(ref_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "transcript": eng.get_reference_transcript(p),
                }
            )
    return {"files": files}


class SaveRefTranscriptRequest(BaseModel):
    path: str
    transcript: str


@app.put("/api/references/transcript")
def api_save_reference_transcript(body: SaveRefTranscriptRequest):
    eng = get_engine()
    eng.save_reference_transcript(body.path, body.transcript)
    return {"saved": True, "transcript": body.transcript.strip()}


@app.post("/api/references/upload")
async def api_upload_reference(file: UploadFile = File(...)):
    eng = get_engine()
    ref_dir = Path(eng.config.reference_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    raw_name = Path(file.filename or "recording.wav").name
    data = await file.read()
    # Normalize browser mic WebM/Opus recordings cleanly into 48kHz WAV so all browsers work
    if raw_name.lower().endswith((".webm", ".opus", ".ogg")):
        try:
            audio, sr = load_audio(data, target_sr=48000, mono=True)
            wav_bytes, _ = save_audio_bytes(audio, sr, fmt="wav")
            raw_name = Path(raw_name).stem + ".wav"
            data = wav_bytes
        except Exception:
            pass
    dest = ref_dir / raw_name
    dest.write_bytes(data)
    return {"name": dest.name, "path": str(dest)}


@app.get("/api/references/file/{filename}")
def api_get_reference_file(filename: str):
    eng = get_engine()
    p = Path(eng.config.reference_dir) / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Reference file not found")
    return FileResponse(str(p))


class AnalyzeRefRequest(BaseModel):
    path: str
    pitch_extractor: str = "rmvpe"
    voice_id: Optional[str] = None


@app.post("/api/references/analyze")
def api_analyze_reference(body: AnalyzeRefRequest):
    eng = get_engine()
    try:
        return eng.analyze_reference(body.path, pitch_extractor=body.pitch_extractor, voice_id=body.voice_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class TranscribeRefRequest(BaseModel):
    path: str
    language: str = "en"


@app.post("/api/references/transcribe")
def api_transcribe_reference(body: TranscribeRefRequest):
    eng = get_engine()
    try:
        return eng.transcribe_reference(body.path, language=body.language)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class AutotunePreviewRequest(BaseModel):
    f0_hz: list[float]
    pitch_shift_semitones: float = 0.0
    key: str = "auto"
    scale: str = "chromatic"
    strength: float = 0.85
    retune_speed_ms: float = 25.0
    preserve_vibrato: float = 0.75
    despike: bool = True
    frame_rate_hz: float = 22050.0 / 256.0


@app.post("/api/pitch/autotune-preview")
def api_autotune_preview(body: AutotunePreviewRequest):
    import numpy as np

    f0 = np.asarray(body.f0_hz, dtype=np.float32)
    if body.pitch_shift_semitones != 0.0:
        fac = 2.0 ** (body.pitch_shift_semitones / 12.0)
        f0 = np.where(f0 > 0.0, f0 * fac, 0.0).astype(np.float32)
    tuned, meta = autotune_f0_contour(
        f0,
        AutotuneSettings(
            enabled=True,
            key=body.key,
            scale=body.scale,
            strength=body.strength,
            retune_speed_ms=body.retune_speed_ms,
            preserve_vibrato=body.preserve_vibrato,
            despike=body.despike,
        ),
        frame_rate_hz=body.frame_rate_hz,
    )
    return {"f0_tuned_hz": tuned.tolist(), **meta}


class DebugPitchRequest(BaseModel):
    f0_hz: list[float]
    frame_rate_hz: float = 22050.0 / 256.0


@app.post("/api/pitch/debug-audio")
def api_debug_pitch_audio(body: DebugPitchRequest):
    wav_bytes = get_engine().debug_pitch_wav(body.f0_hz, frame_rate_hz=body.frame_rate_hz)
    return Response(content=wav_bytes, media_type="audio/wav")


# ---------------------------------------------------------------------------
# Synthesis, Batch, History & Dictionary
# ---------------------------------------------------------------------------


class AutotunePayload(BaseModel):
    enabled: bool = False
    mode: str = "pre"
    key: str = "auto"
    scale: str = "chromatic"
    strength: float = 0.85
    retune_speed_ms: float = 25.0
    preserve_vibrato: float = 0.75
    despike: bool = True
    post_strength: float = 0.7


class RVCPayload(BaseModel):
    enabled: bool = False
    model_path: Optional[str] = None
    index_path: Optional[str] = None
    f0_up_key: float = 0.0
    index_rate: float = 0.45
    protect: float = 0.33
    rms_mix_rate: float = 0.25
    f0_lock: bool = True
    consonant_clarity: float = 0.0
    ref_blend: float = 0.0


class VoxCPM2Payload(BaseModel):
    mode: str = "prompt_lora"
    style_prompt: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 25
    seed: int = -1
    max_len: int = 2048
    prompt_wav_path: Optional[str] = None
    prompt_text: Optional[str] = None
    reference_wav_path: Optional[str] = None


class SeedVCPayload(BaseModel):
    auto_f0_adjust: bool = True
    diffusion_steps: int = 45
    inference_cfg_rate: float = 0.7
    length_adjust: float = 1.0
    semi_tone_shift: int = 0
    target_prompt_path: Optional[str] = None


class SynthesizePayload(BaseModel):
    voice_id: str = ""
    transcript: str = ""
    reference_audio_path: Optional[str] = None
    disable_reference: bool = False
    direct_rvc: bool = False
    engine: str = "talknet"
    pitch_shift_semitones: float = 0.0
    speed: float = 1.0
    pitch_extractor: str = "rmvpe"
    custom_f0_hz: Optional[list[float]] = None
    custom_f0_frame_rate: Optional[float] = None
    autotune: AutotunePayload = Field(default_factory=AutotunePayload)
    use_srec: bool = False
    use_superres: bool = True
    superres_mode: str = "novasr"
    fix_ay_diphthongs: bool = True
    denoise_strength: float = 35.0
    normalize_output: bool = True
    rvc: RVCPayload = Field(default_factory=RVCPayload)
    voxcpm2: VoxCPM2Payload = Field(default_factory=VoxCPM2Payload)
    seedvc: SeedVCPayload = Field(default_factory=SeedVCPayload)
    output_format: str = "wav"
    output_sample_rate: Optional[int] = None


@app.post("/api/synthesize")
def api_synthesize(body: SynthesizePayload):
    eng = get_engine()
    try:
        req = SynthesisRequest(
            voice_id=body.voice_id,
            transcript=body.transcript,
            reference_audio_path=body.reference_audio_path,
            disable_reference=body.disable_reference,
            direct_rvc=body.direct_rvc,
            engine=body.engine,
            pitch_shift_semitones=body.pitch_shift_semitones,
            speed=body.speed,
            pitch_extractor=body.pitch_extractor,
            custom_f0_hz=body.custom_f0_hz,
            custom_f0_frame_rate=body.custom_f0_frame_rate,
            autotune=AutotuneSettings(**body.autotune.model_dump()),
            use_srec=body.use_srec,
            use_superres=body.use_superres,
            superres_mode=body.superres_mode,
            fix_ay_diphthongs=body.fix_ay_diphthongs,
            denoise_strength=body.denoise_strength,
            normalize_output=body.normalize_output,
            rvc=RVCSettings(**body.rvc.model_dump()),
            voxcpm2=VoxCPM2Settings(**body.voxcpm2.model_dump()),
            seedvc=SeedVCSettings(**body.seedvc.model_dump()),
            output_format=body.output_format,
            output_sample_rate=body.output_sample_rate,
        )
        res = eng.generate(req, save_history=True)
        fname = Path(res.output_path).name
        return {
            "id": res.id,
            "audio_url": f"/api/outputs/{fname}",
            "filename": fname,
            "sample_rate": body.output_sample_rate or res.sample_rate,
            "native_sample_rate": res.native_sample_rate,
            "duration_sec": round(len(res.audio) / float(res.sample_rate), 2),
            "arpa": res.arpa,
            "timings_ms": res.timings_ms,
            "detected_key": res.detected_key,
            "detected_scale": res.detected_scale,
            "align_score": res.align_score,
            "used_rvc": res.used_rvc,
            "f0_used_hz": res.f0_used_hz,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class BatchRequest(BaseModel):
    voice_id: str
    lines: list[str]
    speed: float = 1.0
    pitch_shift_semitones: float = 0.0
    use_srec: bool = False
    use_superres: bool = True
    superres_mode: str = "novasr"
    fix_ay_diphthongs: bool = True
    rvc: RVCPayload = Field(default_factory=RVCPayload)
    output_format: str = "wav"


@app.post("/api/batch")
def api_batch(body: BatchRequest):
    eng = get_engine()
    lines = [l.strip() for l in body.lines if l.strip()]
    if not lines:
        raise HTTPException(status_code=400, detail="No lines provided.")
    results = []
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, line in enumerate(lines, start=1):
            req = SynthesisRequest(
                voice_id=body.voice_id,
                transcript=line,
                disable_reference=True,
                speed=body.speed,
                pitch_shift_semitones=body.pitch_shift_semitones,
                use_srec=body.use_srec,
                use_superres=body.use_superres,
                superres_mode=body.superres_mode,
                fix_ay_diphthongs=body.fix_ay_diphthongs,
                rvc=RVCSettings(**body.rvc.model_dump()),
                output_format=body.output_format,
            )
            res = eng.generate(req, save_history=True)
            fname = Path(res.output_path).name
            zf.write(res.output_path, f"{i:03d}_{fname}")
            results.append({"line": line, "audio_url": f"/api/outputs/{fname}", "timings_ms": res.timings_ms})

    out_zip = Path(eng.config.outputs_dir) / f"batch_{results[0]['audio_url'].split('/')[-1].split('.')[0]}.zip"
    out_zip.write_bytes(zip_buf.getvalue())
    return {"items": results, "zip_url": f"/api/outputs/{out_zip.name}"}


@app.get("/api/history")
def api_history(limit: int = Query(100, ge=1, le=500), archived: bool = False):
    return {"items": get_engine().list_history(limit=limit, archived=archived)}


@app.post("/api/history/{item_id}/archive")
def api_history_archive(item_id: str):
    try:
        item = get_engine().archive_history_item(item_id, restore=False)
        return {"status": "archived", "item": item}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/history/{item_id}/unarchive")
def api_history_unarchive(item_id: str):
    try:
        item = get_engine().archive_history_item(item_id, restore=True)
        return {"status": "restored", "item": item}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/history/{item_id}")
def api_history_delete(item_id: str, archived: bool = False):
    ok = get_engine().delete_history_item(item_id, archived=archived)
    if not ok:
        raise HTTPException(status_code=404, detail="History item not found")
    return {"deleted": True, "id": item_id}


@app.get("/api/outputs/archived/{filename}")
def api_get_archived_output(filename: str):
    eng = get_engine()
    p = Path(eng.config.archive_dir) / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Archived output file not found")
    return FileResponse(str(p))


@app.get("/api/outputs/{filename}")
def api_get_output(filename: str):
    eng = get_engine()
    p = Path(eng.config.outputs_dir) / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(str(p))


@app.get("/api/dictionary")
def api_dict_search(q: str = ""):
    eng = get_engine()
    q_up = q.strip().upper()
    if not q_up:
        sample = list(eng.parser.arpadict.items())[:50]
    else:
        sample = [(k, v) for k, v in eng.parser.arpadict.items() if q_up in k][:50]
    return {"total": len(eng.parser.arpadict), "entries": [{"word": k, "phonemes": v} for k, v in sample]}


class DictAddPayload(BaseModel):
    word: str
    phonemes: str


@app.post("/api/dictionary")
def api_dict_add(body: DictAddPayload):
    eng = get_engine()
    try:
        eng.parser.add_dictionary_word(body.word, body.phonemes, persist=True)
        return {"status": "added", "word": body.word.upper(), "phonemes": body.phonemes.upper()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------------------------
# Easy Train Tab API (Upload -> VAD Slice -> Whisper Transcribe -> Review -> Train TalkNet + RVC!)
# ---------------------------------------------------------------------------


def _get_project(name: str) -> DatasetProject:
    eng = get_engine()
    return DatasetProject(Path(eng.config.training_dir), name)


def _proj_stats(eng: ControllableTalkNet2, proj: DatasetProject) -> dict[str, Any]:
    info = eng.system_info()
    stats = proj.get_stats(
        device_mem_gb=info.get("active_memory_gb"),
        is_shared_mem=bool(info.get("is_shared_memory", False)),
    )
    stats["resume_info"] = get_project_resume_info(proj, Path(eng.config.models_dir))
    return stats


@app.get("/api/train/projects")
def api_list_projects():
    eng = get_engine()
    troot = Path(eng.config.training_dir)
    troot.mkdir(parents=True, exist_ok=True)
    projs = []
    for d in sorted(troot.iterdir()):
        if d.is_dir():
            projs.append(_proj_stats(eng, DatasetProject(troot, d.name)))
    return {"projects": projs}


@app.delete("/api/train/projects/{name}")
def api_delete_project(name: str):
    eng = get_engine()
    proj = _get_project(name)
    cur = _jobs.get()
    if cur and cur.get("status") == "running" and cur.get("project") == proj.slug:
        raise HTTPException(status_code=409, detail="Cannot delete training session while a job is actively running for it.")
    troot = Path(eng.config.training_dir).resolve()
    target = proj.root.resolve()
    if not target.is_relative_to(troot) or target == troot:
        raise HTTPException(status_code=403, detail="Invalid training session path.")
    if not target.exists():
        raise HTTPException(status_code=404, detail="Training session not found.")
    shutil.rmtree(target)
    return {"deleted": True, "project": proj.slug}


@app.post("/api/train/projects/{name}/upload")
async def api_train_upload(name: str, files: list[UploadFile] = File(...)):
    eng = get_engine()
    proj = _get_project(name)
    saved = []
    for f in files:
        if not f.filename:
            continue
        p = proj.save_raw_file(f.filename, await f.read())
        saved.append(p.name)
    return {"saved": saved, "stats": _proj_stats(eng, proj)}


class SlicePayload(BaseModel):
    min_sec: float = 1.5
    max_sec: float = 9.5
    silence_db: float = -38.0


@app.post("/api/train/projects/{name}/slice")
def api_train_slice(name: str, body: SlicePayload):
    eng = get_engine()
    proj = _get_project(name)
    try:
        st = _jobs.start_job(
            "slice",
            proj.slug,
            lambda cb, _ev: {
                "clips": len(proj.slice_all_raw(body.min_sec, body.max_sec, body.silence_db, cb)),
                "stats": _proj_stats(eng, proj),
            },
        )
        return {"job_id": st.job_id, "status": st.status}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc))


class TranscribeDatasetPayload(BaseModel):
    language: str = "en"
    whisper_model: Optional[str] = None
    score_alignment: bool = True
    train_device: Optional[str] = None


@app.post("/api/train/projects/{name}/transcribe")
def api_train_transcribe(name: str, body: TranscribeDatasetPayload):
    eng = get_engine()
    proj = _get_project(name)
    tdev = _resolved_train_device(eng, body.train_device)

    def run(cb, _ev):
        temp_whisper = None
        temp_aligner = None
        try:
            if tdev == eng.device:
                whisper = eng.get_whisper()
                aligner = eng.get_aligner() if body.score_alignment else None
            else:
                from talknet2.models.aligner import load_aligner
                from talknet2.whisper_asr import WhisperTranscriber

                temp_whisper = WhisperTranscriber(
                    device=tdev, model_id=body.whisper_model or eng.config.whisper_model
                )
                whisper = temp_whisper
                aligner = (
                    load_aligner(tdev, eng.config.cache_dir, extra_dirs=eng.models.config.all_model_dirs())
                    if body.score_alignment
                    else None
                )
                temp_aligner = aligner

            clips = proj.transcribe_and_score(
                whisper=whisper,
                parser=eng.parser,
                aligner=aligner,
                language=body.language,
                whisper_model=body.whisper_model,
                progress_cb=cb,
            )
            return {"clips": len(clips), "stats": _proj_stats(eng, proj)}
        finally:
            if temp_whisper is not None or temp_aligner is not None:
                del temp_whisper, temp_aligner
                empty_cache(tdev)

    try:
        st = _jobs.start_job("transcribe", proj.slug, run)
        return {"job_id": st.job_id, "status": st.status}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/train/projects/{name}/clips")
def api_train_get_clips(name: str):
    eng = get_engine()
    proj = _get_project(name)
    return {"stats": _proj_stats(eng, proj), "clips": [asdict(c) for c in proj.load_clips()]}


@app.post("/api/train/projects/{name}/auto-clean")
def api_train_auto_clean(name: str):
    eng = get_engine()
    proj = _get_project(name)
    res = proj.auto_clean_clips()
    res["stats"] = _proj_stats(eng, proj)
    return res


class ClipPatchItem(BaseModel):
    id: str
    text: str
    enabled: bool


class ClipsUpdatePayload(BaseModel):
    clips: list[ClipPatchItem]


@app.put("/api/train/projects/{name}/clips")
def api_train_update_clips(name: str, body: ClipsUpdatePayload):
    eng = get_engine()
    proj = _get_project(name)
    existing = {c.id: c for c in proj.load_clips()}
    for item in body.clips:
        if item.id in existing:
            c = existing[item.id]
            c.text = item.text
            c.enabled = item.enabled
            c.oov_words = eng.parser.find_oov_words(c.text)
            flags = [f for f in (c.flags or []) if f not in ("oov", "empty_text")]
            if not c.text.strip():
                flags.append("empty_text")
            if c.oov_words:
                flags.append("oov")
            c.flags = flags
    proj.save_clips(list(existing.values()))
    return {"stats": _proj_stats(eng, proj)}


@app.get("/api/train/projects/{name}/clip/{filename}")
def api_train_clip_audio(name: str, filename: str):
    proj = _get_project(name)
    p = proj.wavs_48k / Path(filename).name
    if not p.exists():
        p = proj.wavs_22k / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(str(p))


class StartTrainPayload(BaseModel):
    voice_name: str
    mode: str = "talknet_and_rvc"  # talknet_and_rvc | singer_and_rvc | rvc_only | talknet_only | singer_only
    preset: str = "standard"  # quick | standard | best
    talknet_sample_rate: int = 22050
    durs_epochs: int = 0
    pitch_epochs: int = 0
    spect_epochs: int = 0
    batch_size: int = 0  # 0 = hardware-auto
    learning_rate: float = 5e-4
    warmstart_voice_id: Optional[str] = None
    freeze_lower_blocks: int = 0
    rvc_sample_rate: int = 48000
    rvc_epochs: int = 0
    rvc_batch_size: int = 0  # 0 = hardware-auto
    rvc_pretrain: str = "titan"
    voxcpm2_rank: int = 64
    voxcpm2_steps: int = 0
    voxcpm2_lr: float = 6e-5
    voxcpm2_auto_tags: bool = True
    seedvc_steps: int = 0
    resume: bool = False
    auto_stop: bool = True
    early_stop_patience: int = 0
    train_device: Optional[str] = None


def _build_train_cfg(body: StartTrainPayload) -> TalkNetTrainConfig:
    return TalkNetTrainConfig(
        mode=body.mode,
        preset=body.preset,
        talknet_sample_rate=body.talknet_sample_rate,
        durs_epochs=body.durs_epochs,
        pitch_epochs=body.pitch_epochs,
        spect_epochs=body.spect_epochs,
        batch_size=body.batch_size,
        learning_rate=body.learning_rate,
        warmstart_voice_id=body.warmstart_voice_id,
        freeze_lower_blocks=body.freeze_lower_blocks,
        rvc_sample_rate=body.rvc_sample_rate,
        rvc_epochs=body.rvc_epochs,
        rvc_batch_size=body.rvc_batch_size,
        rvc_pretrain=body.rvc_pretrain,
        voxcpm2_rank=body.voxcpm2_rank,
        voxcpm2_steps=body.voxcpm2_steps,
        voxcpm2_lr=body.voxcpm2_lr,
        voxcpm2_auto_tags=body.voxcpm2_auto_tags,
        seedvc_steps=body.seedvc_steps,
        resume=body.resume,
        auto_stop=body.auto_stop,
        early_stop_patience=body.early_stop_patience,
        train_device=body.train_device,
    )


@app.post("/api/train/projects/{name}/start")
def api_train_start(name: str, body: StartTrainPayload):
    eng = get_engine()
    proj = _get_project(name)
    tcfg = _build_train_cfg(body)
    tdev = _resolved_train_device(eng, body.train_device)

    def run(cb, cancel_ev, stop_early_ev):
        eng.unload_aux_engines()
        res = train_voice_pipeline(
            project=proj,
            voice_name=body.voice_name,
            output_models_dir=Path(eng.config.models_dir),
            model_manager=eng.models,
            parser=eng.parser,
            device=tdev,
            cache_dir=Path(eng.config.cache_dir),
            train_cfg=tcfg,
            progress_cb=cb,
            cancel_event=cancel_ev,
            stop_early_event=stop_early_ev,
        )
        eng.invalidate_voice_cache(proj.slug)
        return res

    try:
        st = _jobs.start_job("train", proj.slug, run)
        return {"job_id": st.job_id, "status": st.status}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/train/projects/{name}/auto-train")
def api_train_auto(name: str, body: StartTrainPayload):
    eng = get_engine()
    proj = _get_project(name)
    tcfg = _build_train_cfg(body)
    tdev = _resolved_train_device(eng, body.train_device)

    def run(cb, cancel_ev, stop_early_ev):
        eng.unload_aux_engines()
        res = auto_prepare_and_train(
            project=proj,
            voice_name=body.voice_name,
            output_models_dir=Path(eng.config.models_dir),
            model_manager=eng.models,
            parser=eng.parser,
            device=tdev,
            cache_dir=Path(eng.config.cache_dir),
            train_cfg=tcfg,
            whisper_model=eng.config.whisper_model,
            whisper_getter=eng.get_whisper,
            progress_cb=cb,
            cancel_event=cancel_ev,
            stop_early_event=stop_early_ev,
        )
        eng.invalidate_voice_cache(proj.slug)
        return res

    try:
        st = _jobs.start_job("train", proj.slug, run)
        return {"job_id": st.job_id, "status": st.status}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/train/projects/{name}/resume")
def api_train_resume(name: str, body: StartTrainPayload):
    eng = get_engine()
    proj = _get_project(name)
    tcfg = _build_train_cfg(body)
    tdev = _resolved_train_device(eng, body.train_device)

    def run(cb, cancel_ev, stop_early_ev):
        eng.unload_aux_engines()
        res = resume_voice_training(
            project=proj,
            voice_name=body.voice_name,
            output_models_dir=Path(eng.config.models_dir),
            model_manager=eng.models,
            parser=eng.parser,
            device=tdev,
            cache_dir=Path(eng.config.cache_dir),
            train_cfg=tcfg,
            whisper_model=eng.config.whisper_model,
            whisper_getter=eng.get_whisper,
            progress_cb=cb,
            cancel_event=cancel_ev,
            stop_early_event=stop_early_ev,
        )
        eng.invalidate_voice_cache(proj.slug)
        return res

    try:
        st = _jobs.start_job("train", proj.slug, run)
        return {"job_id": st.job_id, "status": st.status}
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/train/status")
def api_train_status(job_id: Optional[str] = None):
    return {"job": _jobs.get(job_id)}


@app.post("/api/train/stop-early")
def api_train_stop_early(job_id: Optional[str] = None):
    return {"stopping_early": _jobs.stop_early(job_id)}


@app.post("/api/train/cancel")
def api_train_cancel(job_id: Optional[str] = None):
    return {"cancelled": _jobs.cancel(job_id)}


def _browser_url(host: str, port: int) -> str:
    """Resolve bind host to a browser-clickable local URL."""
    clean_host = (host or "").strip()
    connect_host = "127.0.0.1" if clean_host in ("", "0.0.0.0", "::") else clean_host
    return f"http://{connect_host}:{int(port)}"


def _open_browser_when_ready(host: str, port: int, stop_event, timeout_sec: float = 20.0) -> None:
    """Poll until the HTTP server accepts TCP connections, then open the default browser once."""
    import socket
    import time
    import webbrowser

    if stop_event.is_set():
        return
    clean_host = (host or "").strip()
    connect_host = "127.0.0.1" if clean_host in ("", "0.0.0.0", "::") else clean_host
    deadline = time.monotonic() + float(timeout_sec)
    url = _browser_url(host, port)
    while not stop_event.is_set() and time.monotonic() < deadline:
        try:
            with socket.create_connection((connect_host, int(port)), timeout=0.4):
                if not stop_event.is_set():
                    webbrowser.open(url)
                return
        except OSError:
            if stop_event.wait(0.25):
                return


def main():
    import argparse
    import threading
    import uvicorn

    cfg = AppConfig.load()
    ap = argparse.ArgumentParser(description="ControllableTalkNet 2.0 Web Studio")
    ap.add_argument("--host", default=cfg.host)
    ap.add_argument("--port", type=int, default=cfg.port)
    ap.add_argument("--device", default=None, help="auto | xpu | cuda | cuda:0 | mps | cpu")
    ap.add_argument("--open-browser", action="store_true", help="Open Web Studio in the default browser once ready")
    ap.add_argument("--no-browser", action="store_true", help="Do not automatically open a browser window")
    args = ap.parse_args()

    if args.device:
        cfg.device = args.device
    global _engine
    _engine = ControllableTalkNet2(cfg)
    info = _engine.system_info()
    print("=" * 64)
    print(f" ControllableTalkNet 2.0  |  http://{args.host}:{args.port}")
    print(f" Active Device : {info['active_device']} ({info['active_name']})")
    print(f" PyTorch / OS  : {info['torch']} | {info['os']}")
    if info["warnings"]:
        for w in info["warnings"]:
            print(f" [!] {w}")
    print("=" * 64)

    stop_browser_ev = threading.Event()
    if args.open_browser and not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(args.host, args.port, stop_browser_ev),
            daemon=True,
        ).start()

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        stop_browser_ev.set()


if __name__ == "__main__":
    main()

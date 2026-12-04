"""Local & legacy model manager: discovers TalkNet/Singer/RVC models across directories, imports zips, pairs RVC."""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from talknet2.config import ROOT_DIR, AppConfig
from talknet2.models.talknet import inspect_nemo_config

SHARED_DRIVE_IDS = {
    "hifisr": "14fOprFAIlCQkVRxsfInhEPG0n-xN4QOa",
    "vqgan32_universal_57000.ckpt": "1wlilvBtlBiAUEqqdqE0AEqo-UKx2X_cL",
    "hifirec": "12gRIdg65xWiSScvFUFPT5JoPRsijQN90",
    "hifigan_universal_g": "1qpgI41wNXFcH-iKq1Y42JlBC9j0je8PW",
    "hifigan_universal_do": "1O63eHZR9t1haCdRHQcEgMfMNxiOciSru",
    "talknet_pretrained_zip": "19wSym9mNEnmzLS9XdPlfNAW9_u-mP1hR",
}


@dataclass
class VoiceModelInfo:
    id: str
    name: str
    path: str
    is_singing: bool
    has_pitch_pred: bool
    has_hifigan: bool
    rvc_model: Optional[str] = None
    rvc_index: Optional[str] = None
    default_pitch_shift: int = 0
    notes: str = ""
    tags: list[str] | None = None
    source: str = "local"
    downloaded: bool = True
    sample_rate: int = 22050
    vocoder_type: str = "hifigan"
    deletable: bool = False
    has_talknet: bool = True
    has_voxcpm2_lora: bool = False
    voxcpm2_lora_dir: Optional[str] = None
    has_seedvc_v1_f0: bool = False
    seedvc_v1_f0_dir: Optional[str] = None


class ModelManager:
    """Scans local models/, extra model directories (e.g. legacy offline installs), RVC folders, and model_lists."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._legacy_index = self._load_legacy_model_lists()
        self._nemo_sr_cache: dict[tuple[str, int], tuple[int, str]] = {}

    def _detect_voice_audio_spec(self, main_nemo: Path, meta: dict[str, Any]) -> tuple[int, str]:
        """Detect (sample_rate, vocoder_type) cleanly from metadata or cached .nemo YAML config."""
        if "sample_rate" in meta and "vocoder_type" in meta:
            return int(meta["sample_rate"]), str(meta["vocoder_type"])
        try:
            key = (str(main_nemo.resolve()), int(main_nemo.stat().st_mtime))
        except Exception:
            return 22050, "hifigan"
        if key in self._nemo_sr_cache:
            return self._nemo_sr_cache[key]
        sr = 22050
        voc = "hifigan"
        try:
            cfg = inspect_nemo_config(main_nemo)
            prep = cfg.get("preprocessor") or {}
            sr = int(prep.get("sample_rate", meta.get("sample_rate", 22050)))
            n_mels = int(cfg.get("n_mels", prep.get("features", 80)))
            voc = "bigvgan_48k" if (sr >= 44100 and n_mels == 256) else "hifigan"
        except Exception:
            pass
        if "sample_rate" in meta:
            sr = int(meta["sample_rate"])
        if "vocoder_type" in meta:
            voc = str(meta["vocoder_type"])
        self._nemo_sr_cache[key] = (sr, voc)
        return sr, voc

    def _load_legacy_model_lists(self) -> dict[str, dict[str, Any]]:
        """Map drive_id -> {name, source, is_singing} from model_lists/*.json."""
        mapping: dict[str, dict[str, Any]] = {}
        ml_dir = ROOT_DIR / "model_lists"
        if not ml_dir.exists():
            return mapping
        for fp in sorted(ml_dir.glob("*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                for group in data:
                    src = group.get("source", fp.stem)
                    for ch in group.get("characters", []):
                        did = ch.get("drive_id")
                        if did and did not in mapping:
                            mapping[did] = {
                                "name": ch.get("name", did),
                                "source": src,
                                "is_singing": bool(ch.get("is_singing", False)),
                            }
            except Exception:
                continue
        return mapping

    def _read_meta(self, folder: Path) -> dict[str, Any]:
        meta_p = folder / "talknet2_meta.json"
        if meta_p.exists():
            try:
                return json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def save_voice_meta(self, voice_id: str, updates: dict[str, Any]) -> VoiceModelInfo:
        info = self.get_voice(voice_id)
        if not info:
            raise FileNotFoundError(f"Voice not found: {voice_id}")
        folder = Path(info.path)
        meta = self._read_meta(folder)
        meta.update(updates)
        # Try saving next to model; if read-only dir, save in app cache metadata map
        try:
            (folder / "talknet2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception:
            fallback = Path(self.config.cache_dir) / "voice_meta"
            fallback.mkdir(parents=True, exist_ok=True)
            (fallback / f"{voice_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        updated = self.get_voice(voice_id)
        assert updated is not None
        return updated

    def _read_cached_meta(self, voice_id: str) -> dict[str, Any]:
        p = Path(self.config.cache_dir) / "voice_meta" / f"{voice_id}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def list_voices(self, include_remote_legacy: bool = False) -> list[VoiceModelInfo]:
        voices: list[VoiceModelInfo] = []
        seen_ids: set[str] = set()

        for root in self.config.all_model_dirs():
            if not root.exists():
                continue
            for entry in sorted(root.iterdir()):
                if not entry.is_dir():
                    continue
                if entry.name.lower() == "rvc":
                    continue
                spect_p = entry / "TalkNetSpect.nemo"
                singer_p = entry / "TalkNetSinger.nemo"
                has_talknet = spect_p.exists() or singer_p.exists()
                vox_dir = entry / "voxcpm2_lora"
                has_vox = vox_dir.is_dir() and (
                    (vox_dir / "lora_weights.safetensors").exists() or (vox_dir / "lora_weights.ckpt").exists()
                )
                seed_dir = entry / "seedvc_v1_f0"
                has_seed = seed_dir.is_dir() and (seed_dir / "ft_model.pth").exists()
                if not has_talknet and not has_vox and not has_seed:
                    continue

                vid = entry.name
                if vid in seen_ids:
                    continue
                seen_ids.add(vid)

                meta = {**self._read_meta(entry), **self._read_cached_meta(vid)}
                legacy = self._legacy_index.get(vid, {})
                name = meta.get("name") or legacy.get("name") or vid
                source = meta.get("source") or legacy.get("source") or root.name

                is_singing = singer_p.exists() or has_seed or bool(legacy.get("is_singing", False))
                has_pitch_pred = (entry / "TalkNetDurs.nemo").exists() and (entry / "TalkNetPitch.nemo").exists()
                has_hifigan = (entry / "hifiganmodel").exists()
                if has_talknet:
                    voice_sr, voc_type = self._detect_voice_audio_spec(singer_p if singer_p.exists() else spect_p, meta)
                elif has_vox:
                    voice_sr, voc_type = 48000, "voxcpm2"
                else:
                    voice_sr, voc_type = 44100, "seedvc_bigvgan_44k"

                # Auto-detect sibling RVC .pth / .index inside voice folder unless overridden in meta
                rvc_model = meta.get("rvc_model")
                rvc_index = meta.get("rvc_index")
                if not rvc_model:
                    pths = sorted(entry.glob("*.pth"))
                    if pths:
                        rvc_model = str(pths[0])
                if not rvc_index and rvc_model:
                    idxs = sorted(entry.glob("*.index"))
                    if idxs:
                        rvc_index = str(idxs[0])

                voices.append(
                    VoiceModelInfo(
                        id=vid,
                        name=name,
                        path=str(entry),
                        is_singing=is_singing,
                        has_pitch_pred=has_pitch_pred,
                        has_hifigan=has_hifigan,
                        rvc_model=rvc_model,
                        rvc_index=rvc_index,
                        default_pitch_shift=int(meta.get("default_pitch_shift", 0)),
                        notes=str(meta.get("notes", "")),
                        tags=list(meta.get("tags", [])),
                        source=source,
                        downloaded=True,
                        sample_rate=voice_sr,
                        vocoder_type=voc_type,
                        deletable=self._is_managed_path(entry, include_rvc=False),
                        has_talknet=has_talknet,
                        has_voxcpm2_lora=has_vox,
                        voxcpm2_lora_dir=str(vox_dir) if has_vox else None,
                        has_seedvc_v1_f0=has_seed,
                        seedvc_v1_f0_dir=str(seed_dir) if has_seed else None,
                    )
                )

        if include_remote_legacy:
            for did, info in sorted(self._legacy_index.items(), key=lambda kv: kv[1]["name"].lower()):
                if did in seen_ids:
                    continue
                voices.append(
                    VoiceModelInfo(
                        id=did,
                        name=info["name"],
                        path=str(Path(self.config.models_dir) / did),
                        is_singing=info["is_singing"],
                        has_pitch_pred=True,
                        has_hifigan=True,
                        source=info["source"],
                        downloaded=False,
                    )
                )

        return voices

    def get_voice(self, voice_id: str) -> Optional[VoiceModelInfo]:
        for v in self.list_voices(include_remote_legacy=False):
            if v.id == voice_id or v.name.lower() == voice_id.lower():
                return v
        return None

    def _is_managed_path(self, target: Path, include_rvc: bool = True) -> bool:
        try:
            res = target.resolve()
            models_root = Path(self.config.models_dir).resolve()
            if res.is_relative_to(models_root) and res != models_root:
                return True
            if include_rvc:
                rvc_root = Path(self.config.rvc_models_dir).resolve()
                if res.is_relative_to(rvc_root) and res != rvc_root:
                    return True
        except Exception:
            pass
        return False

    def list_rvc_models(self) -> list[dict[str, Any]]:
        """List all standalone and per-voice RVC .pth models + matching .index files."""
        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        roots = [Path(self.config.rvc_models_dir), *self.config.all_model_dirs()]
        for root in roots:
            if not root.exists():
                continue
            for pth in sorted(root.rglob("*.pth")):
                # Ignore pretrained_v2 base training checkpoints and non-RVC engine folders (Seed-VC / VoxCPM2)
                if pth.name.lower().startswith(("f0g", "f0d", "g_", "d_")):
                    continue
                low_parts = {part.lower() for part in pth.parts}
                if "seedvc_v1_f0" in low_parts or "voxcpm2_lora" in low_parts:
                    continue
                key = str(pth.resolve())
                if key in seen:
                    continue
                seen.add(key)
                idxs = sorted(pth.parent.glob("*.index"))
                matched_idx = None
                for idx in idxs:
                    if pth.stem.lower() in idx.stem.lower():
                        matched_idx = str(idx)
                        break
                if not matched_idx and idxs:
                    matched_idx = str(idxs[0])
                results.append(
                    {
                        "name": pth.stem,
                        "path": str(pth),
                        "index_path": matched_idx,
                        "size_mb": round(pth.stat().st_size / (1024 * 1024), 1),
                        "deletable": self._is_managed_path(pth, include_rvc=True),
                    }
                )
        return results

    def delete_voice(self, voice_id: str) -> str:
        """Delete a local voice folder inside models_dir (protects external read-only folders)."""
        info = self.get_voice(voice_id)
        if not info:
            raise FileNotFoundError(f"Voice not found: {voice_id}")
        vdir = Path(info.path)
        if not self._is_managed_path(vdir, include_rvc=False):
            raise PermissionError(f"Cannot delete external read-only voice outside models_dir: {vdir}")
        shutil.rmtree(vdir)
        return str(vdir)

    def delete_rvc_model(self, path: str) -> str:
        """Delete a managed RVC .pth model (and sibling matching .index if present)."""
        target = Path(path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"RVC model not found: {path}")
        if not self._is_managed_path(target, include_rvc=True):
            raise PermissionError(f"Cannot delete external read-only RVC model outside models_dir: {target}")
        stem_low = target.stem.lower()
        for idx in target.parent.glob("*.index"):
            if idx.stem.lower() == stem_low or idx.stem.lower().startswith(stem_low):
                idx.unlink(missing_ok=True)
        target.unlink()
        return str(target)

    def import_voice_zip(self, zip_bytes: bytes, voice_name: str) -> VoiceModelInfo:
        """Import a zipped TalkNet/Singer (and optional RVC) voice into models/<slug>/."""
        slug = "".join(c if (c.isalnum() or c in "-_") else "_" for c in voice_name.strip()) or "imported_voice"
        dest = Path(self.config.models_dir) / slug
        dest.mkdir(parents=True, exist_ok=True)
        import io

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                if not fname or fname.startswith("."):
                    continue
                with zf.open(member) as src, open(dest / fname, "wb") as dst:
                    shutil.copyfileobj(src, dst)

        (dest / "talknet2_meta.json").write_text(
            json.dumps({"name": voice_name.strip() or slug, "source": "imported"}, indent=2),
            encoding="utf-8",
        )
        info = self.get_voice(slug)
        if not info:
            raise ValueError("ZIP did not contain TalkNetSpect.nemo or TalkNetSinger.nemo.")
        return info

    def ensure_shared_asset(self, filename: str) -> Path:
        """Find shared asset (hifisr, hifirec, vqgan32_universal_57000.ckpt) or download via gdown."""
        existing = self.config.find_shared_asset(filename)
        if existing is not None:
            return existing

        drive_id = SHARED_DRIVE_IDS.get(filename)
        if not drive_id:
            raise FileNotFoundError(f"Shared asset not found and no download ID configured: {filename}")

        target = Path(self.config.models_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        import gdown

        gdown.download(f"https://drive.google.com/uc?id={drive_id}", str(target), quiet=False)
        if not target.exists() or target.stat().st_size < 1024:
            raise RuntimeError(f"Failed to download shared asset {filename} from Google Drive.")
        return target

    def ensure_remote_voice(self, drive_id: str) -> VoiceModelInfo:
        existing = self.get_voice(drive_id)
        if existing is not None:
            return existing
        import gdown

        dest = Path(self.config.models_dir) / drive_id
        tmp_zip = Path(self.config.cache_dir) / f"{drive_id}.zip"
        gdown.download(f"https://drive.google.com/uc?id={drive_id}", str(tmp_zip), quiet=False)
        if not tmp_zip.exists() or tmp_zip.stat().st_size < 1024:
            raise RuntimeError(f"Failed to download voice {drive_id} from Google Drive.")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(dest)
        tmp_zip.unlink(missing_ok=True)
        info = self.get_voice(drive_id)
        if not info:
            raise RuntimeError(f"Downloaded archive for {drive_id} did not contain TalkNet models.")
        return info

    def to_dict(self, info: VoiceModelInfo) -> dict[str, Any]:
        return asdict(info)

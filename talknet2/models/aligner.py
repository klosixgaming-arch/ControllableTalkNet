"""GPU/XPU-accelerated QuartzNet CTC duration aligner (no NeMo dependency)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from talknet2.models.features import AudioToMelSpectrogramPreprocessor
from talknet2.models.jasper import ConvASRDecoder, ConvASREncoder
from talknet2.models.talknet import _file_fingerprint, read_nemo_archive

ALIGNER_NGC_URL = (
    "https://api.ngc.nvidia.com/v2/models/nvidia/nemo/asr_talknet_aligner/"
    "versions/1.0.0rc1/files/qn5x5_libri_tts_phonemes.nemo"
)
ALIGNER_FILENAME = "qn5x5_libri_tts_phonemes.nemo"


def forward_extractor(tokens: list[int], log_probs: np.ndarray, blank: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact TalkNet Viterbi forced-alignment forward pass (returns state scores f and backpointers p)."""
    n, m = len(tokens), log_probs.shape[0]
    f = np.full((n + 1, m + 1), -1e9, dtype=np.float64)
    p = np.zeros((n + 1, m + 1), dtype=np.int32)
    f[0, 0] = 0.0

    for s in range(1, n + 1):
        c = tokens[s - 1]
        t_start = (s + 1) // 2
        if t_start > m:
            break
        lp_c = log_probs[t_start - 1 : m, c]
        prev_col = f[s, t_start - 1 : m]
        # Vectorized over valid t for each s (still follows exact recurrence sequentially for prev same-state)
        is_simple = s == 1 or c == blank or (s >= 3 and c == tokens[s - 3])
        for idx, t in enumerate(range(t_start, m + 1)):
            val = lp_c[idx]
            f_stay = f[s, t - 1]
            if s == 1:
                f[s, t] = val + f_stay
                p[s, t] = 0
            elif is_simple:
                f_prev = f[s - 1, t - 1]
                if f_stay >= f_prev:
                    f[s, t] = val + f_stay
                    p[s, t] = 0
                else:
                    f[s, t] = val + f_prev
                    p[s, t] = 1
            else:
                f_prev = f[s - 1, t - 1]
                f_skip = f[s - 2, t - 1]
                if f_stay >= f_prev and f_stay >= f_skip:
                    f[s, t] = val + f_stay
                    p[s, t] = 0
                elif f_prev >= f_skip:
                    f[s, t] = val + f_prev
                    p[s, t] = 1
                else:
                    f[s, t] = val + f_skip
                    p[s, t] = 2
    return f, p


def backward_extractor(f: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, float]:
    """Backtrack optimal durations and return (durs, avg_log_prob_score)."""
    n, m = f.shape[0] - 1, f.shape[1] - 1
    durs = np.zeros(n, dtype=np.int64)
    if f[-1, -1] >= f[-2, -1]:
        s, t = n, m
        total_score = float(f[-1, -1])
    else:
        s, t = n - 1, m
        total_score = float(f[-2, -1])

    while s > 0 and t > 0:
        durs[s - 1] += 1
        s -= int(p[s, t])
        t -= 1

    avg_score = total_score / max(m, 1)
    return durs, avg_score


def rescale_durations(durs_src: np.ndarray, target_total_frames: int) -> np.ndarray:
    """Rescale integer per-state durations (e.g. 86.13 fps -> 100.0 fps) preserving exact sum and active phonemes."""
    durs = np.asarray(durs_src, dtype=np.int64).reshape(-1)
    if target_total_frames <= 0 or durs.size == 0 or int(durs.sum()) <= 0:
        return np.zeros_like(durs, dtype=np.int64)
    src_total = int(durs.sum())
    target = int(target_total_frames)
    if src_total == target:
        return durs.copy()

    cum = np.cumsum(durs, dtype=np.float64)
    scaled = np.rint(cum * (float(target) / float(cum[-1]))).astype(np.int64)
    scaled = np.maximum.accumulate(np.clip(scaled, 0, target))
    scaled[-1] = target
    out = np.diff(np.concatenate([[0], scaled])).astype(np.int64)

    # Preserve >= 1 frame on every originally active phoneme/state when target has enough frames
    active_mask = durs > 0
    if target >= int(active_mask.sum()):
        zeros = np.where(active_mask & (out == 0))[0]
        for idx in zeros:
            donor = int(np.argmax(out))
            if out[donor] > 1:
                out[donor] -= 1
                out[idx] += 1
    return out


_DIPHTHONG_NUCLEI = {
    "EY": "EH",
    "AY": "AA",
}


def stabilize_sustained_diphthongs(
    token_ids: list[int],
    durs: np.ndarray,
    vocab_labels: list[str],
    frame_rate_hz: float,
    threshold_sec: float = 0.30,
    tail_sec: float = 0.20,
) -> tuple[list[int], np.ndarray]:
    """
    Prevent sustained EY/AY diphthongs from collapsing into the off-glide ("ee" / IY) artifact.

    For sustained vowels (>= threshold_sec), anchors the initial open nucleus (EH for EY, AA for AY)
    while reserving only the final ~tail_sec for the diphthong off-glide, keeping total duration exact.
    """
    durs_arr = np.asarray(durs, dtype=np.int64).reshape(-1)
    if len(durs_arr) != 2 * len(token_ids) + 1 or not token_ids:
        return list(token_ids), durs_arr

    label2id = {lbl: idx for idx, lbl in enumerate(vocab_labels)}
    min_span = max(18, int(round(float(threshold_sec) * float(frame_rate_hz))))
    target_tail = max(14, int(round(float(tail_sec) * float(frame_rate_hz))))

    new_tokens: list[int] = []
    new_durs: list[int] = [int(durs_arr[0])]
    changed = False

    for i, tok in enumerate(token_ids):
        d_tok = int(durs_arr[2 * i + 1])
        d_blank = int(durs_arr[2 * i + 2])
        span = d_tok + d_blank
        lbl = vocab_labels[tok] if 0 <= tok < len(vocab_labels) else ""
        nuc_lbl = _DIPHTHONG_NUCLEI.get(lbl)
        if nuc_lbl and span >= min_span and nuc_lbl in label2id:
            nuc_id = label2id[nuc_lbl]
            tail = min(target_tail, span // 2)
            lead = span - tail
            new_tokens.extend([nuc_id, int(tok)])
            new_durs.extend([1, max(0, lead - 1), 1, max(0, tail - 1)])
            changed = True
        else:
            new_tokens.append(int(tok))
            new_durs.extend([d_tok, d_blank])

    if not changed:
        return list(token_ids), durs_arr
    return new_tokens, np.asarray(new_durs, dtype=np.int64)


class QuartzNetAligner(nn.Module):
    """Plain-PyTorch EncDecCTCModel for `asr_talknet_aligner` (runs on GPU/XPU/ROCm/CPU)."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        prep_params = {k: v for k, v in cfg["preprocessor"].items() if k != "_target_"}
        enc_params = {k: v for k, v in cfg["encoder"].items() if k != "_target_"}
        dec_params = {k: v for k, v in cfg["decoder"].items() if k != "_target_"}

        self.preprocessor = AudioToMelSpectrogramPreprocessor(**prep_params)
        self.encoder = ConvASREncoder(**enc_params)
        self.decoder = ConvASRDecoder(**dec_params)

    @property
    def blank_id(self) -> int:
        return self.decoder.num_classes_with_blank - 1

    @torch.inference_mode()
    def forward(self, audio: torch.Tensor, audio_len: torch.Tensor) -> torch.Tensor:
        mel, mel_len = self.preprocessor(audio, audio_len)
        enc, _ = self.encoder(mel, mel_len)
        return self.decoder(enc)

    @torch.inference_mode()
    def align(self, audio_22k: np.ndarray, token_ids: list[int]) -> tuple[np.ndarray, float]:
        """Compute exact per-state (blank + token) durations and alignment confidence score."""
        dev = next(self.parameters()).device
        wav = torch.from_numpy(np.asarray(audio_22k, dtype=np.float32)).unsqueeze(0).to(dev)
        wav_len = torch.tensor([wav.shape[-1]], dtype=torch.long, device=dev)

        log_probs = self(wav, wav_len)[0].detach().cpu().numpy()

        # Interleave blanks: [blank, t0, blank, t1, ..., blank]
        blank = self.blank_id
        target_tokens = [blank]
        for tok in token_ids:
            target_tokens.extend([int(tok), blank])

        if len(token_ids) > log_probs.shape[0]:
            raise ValueError(
                f"Transcript has more phonemes ({len(token_ids)}) than audio frames ({log_probs.shape[0]}). "
                "Reference audio may be too short or transcript does not match audio."
            )

        f, p = forward_extractor(target_tokens, log_probs, blank)
        durs, score = backward_extractor(f, p)
        return durs, score


def find_or_download_aligner(cache_dir: str | Path, extra_dirs: Optional[list[Path]] = None) -> Path:
    """Locate existing qn5x5_libri_tts_phonemes.nemo (including legacy NeMo cache) or download from NGC."""
    cache_path = Path(cache_dir) / "assets"
    cache_path.mkdir(parents=True, exist_ok=True)
    local_target = cache_path / ALIGNER_FILENAME
    if local_target.exists() and local_target.stat().st_size > 1_000_000:
        return local_target

    # Check user's legacy NeMo cache and extra dirs
    search_roots = [
        Path.home() / ".cache" / "torch" / "NeMo",
        *(extra_dirs or []),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for match in root.rglob(ALIGNER_FILENAME):
            if match.is_file() and match.stat().st_size > 1_000_000:
                return match

    # Download cleanly from NVIDIA NGC
    tmp_path = local_target.with_suffix(".tmp")
    urllib.request.urlretrieve(ALIGNER_NGC_URL, tmp_path)
    tmp_path.replace(local_target)
    return local_target


def load_aligner(
    device: torch.device | str = "cpu",
    cache_dir: str | Path = ".cache",
    nemo_path: Optional[str | Path] = None,
    extra_dirs: Optional[list[Path]] = None,
) -> QuartzNetAligner:
    """Load QuartzNetAligner onto target device with .safetensors caching."""
    path = Path(nemo_path) if nemo_path else find_or_download_aligner(cache_dir, extra_dirs)
    dev = torch.device(device)

    cdir = Path(cache_dir) / "nemo_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    fp = _file_fingerprint(path)
    st_path = cdir / f"aligner_{fp}.safetensors"
    cfg_path = cdir / f"aligner_{fp}.json"

    cfg: Optional[dict[str, Any]] = None
    sd: Optional[dict[str, torch.Tensor]] = None
    if st_path.exists() and cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            sd = load_safetensors(str(st_path), device="cpu")
        except Exception:
            cfg, sd = None, None

    if cfg is None or sd is None:
        cfg, sd = read_nemo_archive(path)
        try:
            clean_sd = {k: v.detach().cpu().contiguous() for k, v in sd.items() if torch.is_tensor(v)}
            save_safetensors(clean_sd, str(st_path))
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        except Exception:
            pass

    model = QuartzNetAligner(cfg)
    model.load_state_dict(sd, strict=False)
    return model.to(dev).eval()

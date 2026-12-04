"""ControllableTalkNet 2.0 CLI (backwards-compatible + Intel XPU / AMD / NVIDIA / CPU + Autotune + RVC)."""

from __future__ import annotations

import argparse
from pathlib import Path

from talknet2.audio.autotune import SCALES, AutotuneSettings
from talknet2.audio.io import save_audio_bytes
from talknet2.config import AppConfig
from talknet2.pipeline import ControllableTalkNet2, SynthesisRequest
from talknet2.rvc.inference import RVCSettings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ControllableTalkNet 2.0",
        description="Fast, cross-vendor TalkNet + Singing Autotune + RVC v2 CLI",
    )
    p.add_argument("-t", "--text", type=str, required=True, help="Transcript text (supports inline {ARPABET}).")
    p.add_argument("-i", "--reference_audio", type=str, default=None, help="Reference audio path for prosody/singing transfer.")
    p.add_argument("-f", "--pitch_factor", type=float, default=0.0, help="Semitones to shift reference pitch.")
    p.add_argument("--speed", type=float, default=1.0, help="Speaking speed multiplier (for text-only / DRA mode).")
    p.add_argument("-o", "--output", type=str, default=None, help="Output file path (.wav, .flac, .mp3).")
    p.add_argument("-p", "--pitch_options", type=str, nargs="*", default=[], help="Legacy flags: pc (autotune), srec (VQGAN denoise).")
    p.add_argument("-c", "--character", type=str, default=None, help="Voice name or folder ID.")
    p.add_argument("-m", "--custom_model", type=str, default=None, help="Custom model folder name or ID.")
    p.add_argument("--models-dir", type=str, default=None, help="Extra models directory to search.")
    p.add_argument("--device", type=str, default="auto", help="Compute backend: auto | xpu | cuda | cuda:0 | mps | cpu.")
    p.add_argument("--pitch-extractor", type=str, default="rmvpe", choices=["rmvpe", "fcpe", "torchcrepe", "legacy"])
    p.add_argument(
        "--superres-mode",
        type=str,
        default="novasr",
        choices=["novasr", "hifisr", "off"],
        help="Upscaler for 22.05 kHz voices when RVC is off: novasr (48kHz), hifisr (32kHz), or off.",
    )
    p.add_argument("--no-superres", action="store_true", help="Disable super-resolution for 22.05 kHz voices.")
    p.add_argument("--no-fix-ay", action="store_true", help="Disable automatic AY/EY -> 'ee' diphthong stabilization.")

    # Singing autotune options
    p.add_argument("--autotune", action="store_true", help="Enable singing-grade F0 autotune.")
    p.add_argument("--autotune-mode", default="pre", choices=["pre", "post", "both"])
    p.add_argument("--autotune-key", default="auto", help="Key (auto, C, C#, D, ..., B).")
    p.add_argument("--autotune-scale", default="chromatic", choices=["auto", *list(SCALES.keys())])
    p.add_argument("--autotune-strength", type=float, default=0.85)
    p.add_argument("--autotune-speed-ms", type=float, default=25.0)
    p.add_argument("--autotune-vibrato", type=float, default=0.75)

    # RVC v2 options
    p.add_argument("--rvc", action="store_true", help="Enable RVC v2 neural timbre pass.")
    p.add_argument("--rvc-model", type=str, default=None, help="Path to RVC .pth model (defaults to voice's paired RVC).")
    p.add_argument("--rvc-index", type=str, default=None, help="Optional FAISS .index path.")
    p.add_argument("--rvc-index-rate", type=float, default=0.45)
    p.add_argument("--rvc-protect", type=float, default=0.33)
    p.add_argument("--rvc-no-f0-lock", action="store_true", help="Re-extract F0 from TalkNet output instead of locking to target F0.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    voice_id = args.custom_model or args.character
    if not voice_id:
        raise SystemExit("Specify --character / -c or --custom_model / -m.")

    cfg = AppConfig.load()
    cfg.device = args.device
    if args.models_dir and args.models_dir not in cfg.extra_model_dirs:
        cfg.extra_model_dirs.insert(0, args.models_dir)

    engine = ControllableTalkNet2(cfg)
    enable_at = args.autotune or ("pc" in args.pitch_options)
    use_srec = "srec" in args.pitch_options

    out_path = Path(args.output) if args.output else None
    fmt = out_path.suffix.lstrip(".").lower() if out_path else "flac"
    if fmt not in ("wav", "flac", "mp3", "ogg"):
        fmt = "wav"

    req = SynthesisRequest(
        voice_id=voice_id,
        transcript=args.text,
        reference_audio_path=args.reference_audio,
        disable_reference=(args.reference_audio is None),
        pitch_shift_semitones=args.pitch_factor,
        speed=args.speed,
        pitch_extractor=args.pitch_extractor,
        autotune=AutotuneSettings(
            enabled=enable_at,
            mode=args.autotune_mode,
            key=args.autotune_key,
            scale=args.autotune_scale,
            strength=args.autotune_strength,
            retune_speed_ms=args.autotune_speed_ms,
            preserve_vibrato=args.autotune_vibrato,
        ),
        use_srec=use_srec,
        use_superres=not args.no_superres and args.superres_mode != "off",
        superres_mode="off" if args.no_superres else args.superres_mode,
        fix_ay_diphthongs=not args.no_fix_ay,
        rvc=RVCSettings(
            enabled=args.rvc or bool(args.rvc_model),
            model_path=args.rvc_model,
            index_path=args.rvc_index,
            index_rate=args.rvc_index_rate,
            protect=args.rvc_protect,
            f0_lock=not args.rvc_no_f0_lock,
        ),
        output_format=fmt,
    )

    res = engine.generate(req, save_history=(out_path is None))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data, _ = save_audio_bytes(res.audio, res.sample_rate, fmt=fmt)
        out_path.write_bytes(data)
        print(f"Saved: {out_path} ({res.sample_rate} Hz) | timings={res.timings_ms}")
    else:
        print(f"Saved: {res.output_path} ({res.sample_rate} Hz) | timings={res.timings_ms}")


if __name__ == "__main__":
    main()

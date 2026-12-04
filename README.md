# ControllableTalkNet 2.0

Modernized, fast, cross-vendor fork of [SortAnon/ControllableTalkNet](https://github.com/SortAnon/ControllableTalkNet) with zero NVIDIA NeMo, TensorFlow, Hydra, PyTorch Lightning, or `fairseq` runtime dependencies.

## Key Upgrades
- **Cross-Vendor Hardware (Windows & Linux):**
  - **Intel Arc / Core Ultra (e.g. Core Ultra 7 268V vPro / Arc 140V shared memory):** Native `torch.xpu` acceleration for inference and training.
  - **NVIDIA RTX 20 / 30 / 40 / 50 (including Blackwell `sm_120`):** Native PyTorch 2.x + CUDA 12.8+.
  - **AMD Radeon:** Native ROCm on Linux (`--amd-rocm`), plus ONNX Runtime DirectML (`--directml`) for Windows DX12 GPUs.
  - **CPU & Apple Silicon (MPS):** Fast fallback with RMVPE/FCPE and ONNX Runtime.
- **100% Backwards-Compatible Models + Native 48 kHz Studio Mode:**
  - **Native 48 kHz TalkNet / TalkNetSinger:** Trains 256-band log-mel spectrograms at exact `100.0 fps` (`48000 / 480`) paired with pure-PyTorch `BigVGAN-48k` (`kiriyamaX/bigvgan_48khz_256band`) for crisp, full-bandwidth 48 kHz speech and singing without per-voice vocoder training.
  - **All Legacy 22.05 kHz Voices Supported:** Loads existing `TalkNetSpect.nemo`, `TalkNetSinger.nemo`, `TalkNetDurs.nemo`, `TalkNetPitch.nemo`, `hifiganmodel`, `hifisr`, `hifirec`, and `vqgan32_universal_57000.ckpt` (`srec`) seamlessly, plus **NovaSR** (`52 KB`) for instant 48 kHz upscaling or classic 32 kHz HiFi-SR.
- **Singing-Grade Autotune & Interactive Piano Roll:**
  - Vibrato-preserving, key/scale-aware F0 correction (with auto key detection, note hysteresis, octave despiking, and retune glide) applied before synthesis (zero PSOLA metallic artifacts) plus improved voiced-only post-tracking.
  - Interactive browser Piano-Roll canvas to inspect, draw, smooth, and preview F0 contours.
- **Fairseq-Free RVC v2 Integration (Inference + Training):**
  - Uses Hugging Face `transformers` ContentVec (`lengyue233/content-vec-best`) and shared RMVPE.
  - **Direct F0 Lock for Singing:** Feeds TalkNet's exact target/autotuned melody F0 directly into RVC's 40/48 kHz NSF-HiFiGAN vocoder for crisp timbre and locked pitch.
- **Easy Train Voice Wizard (Foolproof 48 kHz Default):**
  - Upload raw recordings -> **1-Click Auto-Prepare & Train (48 kHz)** automatically handles DC/rumble cleanup, VAD slicing (`wavs_48k/` + `wavs_22k/`), Whisper transcription, CTC alignment scoring, bad-clip filtering, hardware-safe batch sizing, atomic checkpoints, and trains **Native 48 kHz TalkNet/TalkNetSinger + 48 kHz RVC v2** automatically.
- **System Light & Dark Mode + AY/EY Diphthong Fix:**
  - Studio UI follows Windows/Linux OS `prefers-color-scheme` automatically by default with manual **System / Light / Dark** switcher.
  - Built-in pronunciation fixes and sustained diphthong stabilization prevent `AY`/`EY` syllables from collapsing into `"ee"` (`IY`) in both TTS and singing.

## Quick Start

### Windows
```bat
:: Auto-detect GPU, or specify explicitly:
setup.bat --intel      :: Intel Core Ultra / Arc (XPU)
setup.bat --nvidia     :: NVIDIA RTX 20/30/40/50 (CUDA 12.8)
setup.bat --directml   :: AMD / DX12 via ONNX DirectML
setup.bat --cpu        :: CPU only

run.bat
```

### Linux
```bash
chmod +x setup.sh run.sh
./setup.sh --intel     # Intel Core Ultra / Arc (XPU, requires Intel xe/Level Zero runtime)
./setup.sh --nvidia    # NVIDIA RTX 20/30/40/50 (CUDA 12.8)
./setup.sh --amd-rocm  # AMD Radeon (ROCm)
./setup.sh --cpu       # CPU only

./run.sh
```

Open `http://127.0.0.1:8050` in your browser.

### CLI Usage
```bash
.venv/Scripts/python controllable_talknet_cli.py \
  -m 1hGy7OUibrYrmkww8zC5G3TIUD_LfLOya \
  -i song_clip.wav \
  -t "Testing singing voice transfer with autotune" \
  --autotune --autotune-key auto --autotune-scale major \
  --rvc --rvc-model models/rvc/my_voice.pth \
  -o output.wav
```

## License
GNU Affero General Public License v3.0 (see [LICENSE](LICENSE)).

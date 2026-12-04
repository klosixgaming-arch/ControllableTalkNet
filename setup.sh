#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================"
echo "  ControllableTalkNet 2.0 - Linux / macOS Installer (uv)"
echo "============================================================"

if ! command -v uv >/dev/null 2>&1; then
  echo "[!] uv not found. Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

BACKEND="${1:-}"
if [ -z "$BACKEND" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    BACKEND="--nvidia"
  elif [ -d /dev/dri ] && lspci 2>/dev/null | grep -qiE "Intel.*(Arc|Lunar Lake|Arrow Lake|Graphics)"; then
    BACKEND="--intel"
  elif [ -e /dev/kfd ] || lspci 2>/dev/null | grep -qiE "AMD|Radeon"; then
    BACKEND="--amd-rocm"
  else
    BACKEND="--cpu"
  fi
fi

echo "Selected backend: $BACKEND"
uv venv --python 3.12 --clear

case "$BACKEND" in
  --intel)
    echo "Installing PyTorch Intel XPU wheels (Intel Arc / Core Ultra 200V)..."
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/xpu
    uv pip install -e ".[onnx]"
    ;;
  --nvidia)
    echo "Installing PyTorch CUDA 12.8 wheels (NVIDIA RTX 20/30/40/50)..."
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    uv pip install -e ".[onnx]"
    ;;
  --amd-rocm)
    echo "Installing PyTorch ROCm wheels (AMD Radeon Linux)..."
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/rocm6.2.4
    uv pip install -e ".[onnx]"
    ;;
  *)
    echo "Installing PyTorch CPU / MPS wheels..."
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    uv pip install -e ".[onnx]"
    ;;
esac

echo ""
echo "Setup complete! Run ./run.sh to launch ControllableTalkNet 2.0."
echo "Usage overrides: ./setup.sh --intel | --nvidia | --amd-rocm | --cpu"

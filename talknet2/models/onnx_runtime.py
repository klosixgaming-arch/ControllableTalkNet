"""Optional ONNX Runtime export & inference runner (DirectML for older AMD/Intel Windows, OpenVINO, CUDA, CPU)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn


def preferred_onnx_providers(device_hint: str = "auto") -> list[str]:
    try:
        import onnxruntime as ort

        avail = ort.get_available_providers()
    except Exception:
        return []

    hint = device_hint.lower()
    if hint == "cpu":
        return ["CPUExecutionProvider"]

    order = [
        "OpenVINOExecutionProvider",
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    if hint.startswith("cuda"):
        order = ["CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    elif hint.startswith("xpu") or hint == "intel":
        order = ["OpenVINOExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    elif hint in ("dml", "directml", "amd"):
        order = ["DmlExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]

    selected = [p for p in order if p in avail]
    return selected or ["CPUExecutionProvider"]


class OnnxVocoderSession:
    """Exports a HiFi-GAN Generator once to ONNX and runs it via DirectML / OpenVINO / CPU."""

    def __init__(self, onnx_path: Path, device_hint: str = "auto"):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = preferred_onnx_providers(device_hint)
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self.active_providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name

    def run(self, mel_np: np.ndarray) -> np.ndarray:
        out = self.session.run(None, {self.input_name: np.asarray(mel_np, dtype=np.float32)})[0]
        return np.asarray(out, dtype=np.float32)


def export_hifigan_to_onnx(
    generator: nn.Module,
    model_path: Path,
    cache_dir: Path,
    opset: int = 17,
) -> Path:
    """Export a weight-norm-removed HiFi-GAN Generator to cached ONNX with dynamic time axis."""
    odir = cache_dir / "onnx_cache"
    odir.mkdir(parents=True, exist_ok=True)
    st = model_path.stat()
    fp = hashlib.sha256(f"{model_path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:16]
    onnx_path = odir / f"hifigan_{fp}.onnx"
    if onnx_path.exists() and onnx_path.stat().st_size > 100_000:
        return onnx_path

    # Export safely on CPU
    orig_dev = next(generator.parameters()).device
    gen_cpu = generator.to("cpu").eval()
    dummy = torch.randn(1, 80, 64, dtype=torch.float32)
    try:
        torch.onnx.export(
            gen_cpu,
            dummy,
            str(onnx_path),
            input_names=["mel"],
            output_names=["audio"],
            dynamic_axes={"mel": {2: "frames"}, "audio": {2: "samples"}},
            opset_version=opset,
            dynamo=False,
        )
    finally:
        gen_cpu.to(orig_dev)
    return onnx_path

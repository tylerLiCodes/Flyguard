"""Export trained weights to edge-friendly formats (ONNX / TensorRT)."""

from __future__ import annotations

import pathlib


def export_model(weights: str | pathlib.Path, fmt: str = "onnx", imgsz: int = 1280, half: bool = False):
    """Export to `fmt` ('onnx' or 'engine' for TensorRT). Returns output path."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Ultralytics is required to export. pip install 'flyguard[ml]'.") from e

    if fmt not in ("onnx", "engine"):
        raise ValueError("fmt must be 'onnx' (portable) or 'engine' (TensorRT/Jetson)")
    model = YOLO(str(weights))
    out = model.export(format=fmt, imgsz=imgsz, half=half)
    return pathlib.Path(out)

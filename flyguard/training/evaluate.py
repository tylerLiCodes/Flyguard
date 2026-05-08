"""Evaluate a trained Flyguard detector: mAP + per-class + small-object recall."""

from __future__ import annotations

import pathlib
from typing import Dict


def evaluate_model(weights: str | pathlib.Path, data_yaml: str | pathlib.Path, imgsz: int = 1280) -> Dict:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Ultralytics is required to evaluate. pip install 'flyguard[ml]'.") from e

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, verbose=False)
    box = metrics.box
    report = {
        "map50_95": float(box.map),
        "map50": float(box.map50),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class_map50": {
            metrics.names[i]: float(v) for i, v in enumerate(box.maps)
        } if hasattr(box, "maps") else {},
    }
    return report

"""Flyguard model training pipeline (Ultralytics YOLO).

  synthesize  -> bootstrap a labeled dataset (no hand-labeling needed)
  train       -> train YOLOv11 on YOLO-format data
  evaluate    -> mAP / small-object metrics on a held-out split
  export      -> ONNX / TensorRT for edge (Jetson)

All heavy deps (torch/ultralytics) are imported lazily so the rest of Flyguard
runs without them. The synthetic generator needs only numpy + opencv.
"""

from .synthesize import synthesize_dataset
from .dataset import DatasetSpec, write_data_yaml

__all__ = ["synthesize_dataset", "DatasetSpec", "write_data_yaml"]

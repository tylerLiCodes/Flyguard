"""Object detection: backend-agnostic.

Backends:
  * ``mock``    — reads ground-truth from ``frame.meta`` (sim) and adds realistic
                  jitter / dropouts. Lets the entire pipeline run with zero ML deps.
  * ``pytorch`` — Ultralytics YOLO (.pt). Real model.
  * ``onnx``    — ONNX Runtime (edge/Jetson friendly).
  * ``tensorrt``— Ultralytics TensorRT engine.

All backends return ``List[Detection]`` in the detector's class space.
"""

from __future__ import annotations

import abc
from typing import List

from ..config import DetectorConfig
from ..types import BBox, Detection, Frame


class Detector(abc.ABC):
    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg

    @abc.abstractmethod
    def detect(self, frame: Frame) -> List[Detection]:
        ...


class MockDetector(Detector):
    """Ground-truth-driven detector for simulation/testing.

    Reads ``frame.meta['detections']`` — a list of dicts
    ``{"label","bbox":(x1,y1,x2,y2),"confidence"?}`` — applies small positional
    jitter and occasional dropouts to emulate a real model, and filters by the
    configured confidence threshold.
    """

    def __init__(self, cfg: DetectorConfig, jitter_px: float = 1.5, dropout: float = 0.0, seed: int = 0):
        super().__init__(cfg)
        import numpy as np

        self._np = np
        self._rng = np.random.default_rng(seed)
        self._jitter = jitter_px
        self._dropout = dropout

    def detect(self, frame: Frame) -> List[Detection]:
        gt = (frame.meta or {}).get("detections", [])
        out: List[Detection] = []
        for d in gt:
            label = d["label"]
            if label not in self.cfg.classes:
                continue
            if self._dropout and self._rng.random() < self._dropout:
                continue
            x1, y1, x2, y2 = d["bbox"]
            j = self._jitter
            if j:
                x1 += self._rng.uniform(-j, j)
                y1 += self._rng.uniform(-j, j)
                x2 += self._rng.uniform(-j, j)
                y2 += self._rng.uniform(-j, j)
            conf = float(d.get("confidence", 0.9))
            if conf < self.cfg.confidence_threshold:
                continue
            out.append(Detection(bbox=BBox(x1, y1, x2, y2), label=label, confidence=conf))
        return out


class UltralyticsDetector(Detector):
    """YOLO via Ultralytics (pytorch / tensorrt). Lazy-imports torch."""

    def __init__(self, cfg: DetectorConfig):
        super().__init__(cfg)
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "Ultralytics is required for the pytorch/tensorrt detector backends. "
                "Install with: pip install 'flyguard[ml]', or use detector.backend=mock."
            ) from e
        if not cfg.model_path:
            raise ValueError("detector.model_path is required for the YOLO backend")
        self._model = YOLO(cfg.model_path)

    def detect(self, frame: Frame) -> List[Detection]:  # pragma: no cover - needs torch+model
        if frame.image is None:
            return []
        res = self._model.predict(
            frame.image,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.confidence_threshold,
            iou=self.cfg.iou_threshold,
            verbose=False,
        )[0]
        names = res.names
        out: List[Detection] = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            label = names[int(b.cls[0])]
            conf = float(b.conf[0])
            out.append(Detection(bbox=BBox(x1, y1, x2, y2), label=label, confidence=conf))
        return out


class OnnxDetector(Detector):
    """ONNX Runtime backend for edge inference (Jetson/Coral hosts)."""

    def __init__(self, cfg: DetectorConfig):
        super().__init__(cfg)
        try:
            import onnxruntime as ort  # type: ignore
            import numpy as np  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "onnxruntime is required for the onnx backend. "
                "Install with: pip install 'flyguard[ml]'."
            ) from e
        if not cfg.model_path:
            raise ValueError("detector.model_path is required for the ONNX backend")
        self._sess = ort.InferenceSession(cfg.model_path, providers=ort.get_available_providers())

    def detect(self, frame: Frame) -> List[Detection]:  # pragma: no cover - needs model
        # Ultralytics-exported ONNX postprocessing is non-trivial; for brevity we
        # recommend running .pt/.engine via UltralyticsDetector. This stub keeps
        # the interface and provider wiring; plug in NMS for a bespoke model.
        raise NotImplementedError(
            "ONNX raw postprocessing is model-specific. Use the 'pytorch'/'tensorrt' "
            "backend via Ultralytics, which handles NMS, or implement decode here."
        )


def build_detector(cfg: DetectorConfig, **kwargs) -> Detector:
    if cfg.backend == "mock":
        return MockDetector(cfg, **kwargs)
    if cfg.backend in ("pytorch", "tensorrt"):
        return UltralyticsDetector(cfg)
    if cfg.backend == "onnx":
        return OnnxDetector(cfg)
    raise ValueError(f"Unknown detector backend: {cfg.backend}")

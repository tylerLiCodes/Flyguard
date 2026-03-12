"""Camera source abstraction.

`SimCamera` synthesizes a pasture scene (numpy array) so the full perception ->
targeting -> fire-control loop runs without any camera or video file. A
`fly_injector` can paint synthetic flies onto these frames for closed-loop
testing. Real sources (video file, GStreamer/CSI, RTSP) require opencv.
"""

from __future__ import annotations

import abc
import time
from typing import Optional

import numpy as np

from ..config import CameraConfig
from ..types import Frame


class CameraSource(abc.ABC):
    @abc.abstractmethod
    def read(self) -> Optional[Frame]:
        """Return the next frame, or None if the stream ended."""

    @abc.abstractmethod
    def release(self) -> None:
        ...

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class SimCamera(CameraSource):
    """Procedurally renders a green pasture with a few cattle-colored blobs.

    Deterministic given a seed so tests are reproducible. The `inject` hook
    lets a fly injector composite targets onto each frame.
    """

    def __init__(self, cfg: CameraConfig, seed: int = 0):
        self.cfg = cfg
        self._i = 0
        self._rng = np.random.default_rng(seed)
        self._t0 = None
        # Optional scene object with `inject(image, frame_index) -> meta_dict`
        # (e.g. flyguard.sim.fly_injector.SceneSimulator). It paints cattle/
        # flies/people onto the frame and returns ground-truth detections.
        self.scene = None

    def _render(self) -> np.ndarray:
        h, w = self.cfg.height, self.cfg.width
        img = np.empty((h, w, 3), dtype=np.uint8)
        # Pasture green with mild noise.
        img[..., 0] = 40   # B
        img[..., 1] = 120  # G
        img[..., 2] = 50   # R
        noise = self._rng.integers(-12, 12, size=(h, w, 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return img

    def read(self) -> Optional[Frame]:
        now = time.time()
        if self._t0 is None:
            self._t0 = now
        img = self._render()
        meta: dict = {}
        if self.scene is not None:
            meta = self.scene.inject(img, self._i) or {}
        frame = Frame(
            timestamp=now,
            index=self._i,
            width=self.cfg.width,
            height=self.cfg.height,
            image=img,
            meta=meta,
        )
        self._i += 1
        return frame

    def release(self) -> None:
        pass


class OpenCVCamera(CameraSource):
    """Video file / RTSP / GStreamer pipeline via OpenCV (optional dep)."""

    def __init__(self, cfg: CameraConfig):
        try:
            import cv2  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "OpenCV is required for video/rtsp/gstreamer camera sources. "
                "Install with: pip install 'flyguard[vision]'"
            ) from e
        self._cv2 = cv2
        if cfg.source == "gstreamer":
            self._cap = cv2.VideoCapture(cfg.path or "", cv2.CAP_GSTREAMER)
        else:
            self._cap = cv2.VideoCapture(cfg.path if cfg.path else 0)
        self.cfg = cfg
        self._i = 0

    def read(self) -> Optional[Frame]:
        ok, img = self._cap.read()
        if not ok:
            return None
        h, w = img.shape[:2]
        frame = Frame(timestamp=time.time(), index=self._i, width=w, height=h, image=img)
        self._i += 1
        return frame

    def release(self) -> None:
        self._cap.release()


def build_camera(cfg: CameraConfig, seed: int = 0) -> CameraSource:
    if cfg.source == "sim":
        return SimCamera(cfg, seed=seed)
    return OpenCVCamera(cfg)

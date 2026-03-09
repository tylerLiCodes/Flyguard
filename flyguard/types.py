"""Shared, dependency-light data structures passed between subsystems.

Plain dataclasses (no numpy/torch required) so the safety core and tests stay
importable without heavy optional deps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple


@dataclass
class BBox:
    """Axis-aligned bounding box in pixel coordinates (x1,y1,x2,y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def center(self) -> Tuple[float, float]:
        return (self.cx, self.cy)

    def iou(self, other: "BBox") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def distance_to(self, px: float, py: float) -> float:
        """Euclidean distance from point to the box (0 if inside)."""
        dx = max(self.x1 - px, 0.0, px - self.x2)
        dy = max(self.y1 - py, 0.0, py - self.y2)
        return (dx * dx + dy * dy) ** 0.5


@dataclass
class Detection:
    """A single detection from the perception model."""

    bbox: BBox
    label: str
    confidence: float


@dataclass
class Track:
    """A tracked object with a stable ID across frames."""

    track_id: int
    bbox: BBox
    label: str
    confidence: float
    age: int = 0            # frames since first seen
    hits: int = 0           # frames matched
    time_since_update: int = 0
    velocity: Tuple[float, float] = (0.0, 0.0)  # px/frame


@dataclass
class Frame:
    """A camera frame + metadata. `image` is an optional numpy array.

    `meta` carries optional ground-truth (e.g. injected flies / cattle boxes in
    simulation) that the mock detector can consume so the full loop runs without
    a trained model.
    """

    timestamp: float
    index: int
    width: int
    height: int
    image: Optional["object"] = None  # numpy ndarray when available
    meta: dict = field(default_factory=dict)


@dataclass
class GimbalState:
    pan_deg: float = 0.0
    tilt_deg: float = 0.0
    settled: bool = True
    target_pan_deg: float = 0.0
    target_tilt_deg: float = 0.0


class FlightMode(str, Enum):
    UNKNOWN = "UNKNOWN"
    ON_GROUND = "ON_GROUND"
    TAKEOFF = "TAKEOFF"
    HOLD = "HOLD"
    MISSION = "MISSION"
    OFFBOARD = "OFFBOARD"
    RTL = "RTL"
    LANDING = "LANDING"


@dataclass
class Telemetry:
    lat: float = 0.0
    lon: float = 0.0
    altitude_m: float = 0.0
    heading_deg: float = 0.0
    groundspeed_mps: float = 0.0
    battery_pct: float = 100.0
    armed: bool = False
    in_air: bool = False
    mode: FlightMode = FlightMode.ON_GROUND
    gps_ok: bool = True
    link_ok: bool = True


@dataclass
class FireEvent:
    """Record of a fire-control decision (fired OR aborted)."""

    timestamp: float
    track_id: int
    fired: bool
    reason: str                      # why fired, or why aborted
    interlocks: dict = field(default_factory=dict)
    pan_deg: float = 0.0
    tilt_deg: float = 0.0
    power_w: float = 0.0
    dwell_ms: float = 0.0

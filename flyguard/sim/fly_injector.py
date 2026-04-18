"""Synthetic pasture scene: cattle, horn flies, and (optionally) a person.

The :class:`SceneSimulator` is the single ground-truth authority for the
simulated camera. Each frame it advances fly motion (random-walk tethered to a
host cow), paints everything onto the image, and returns a ``meta`` dict of
ground-truth detections that :class:`flyguard.perception.detector.MockDetector`
consumes — so the full detect→track→target→fire loop runs with no ML model.

It can also spawn a person (``add_person``) to exercise the human-safety
interlock that inhibits all firing when a person is in frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Fly:
    x: float
    y: float
    host: int            # index of host cow
    alive: bool = True
    vx: float = 0.0
    vy: float = 0.0


@dataclass
class _Cattle:
    cx: float
    cy: float
    w: float
    h: float


class SceneSimulator:
    def __init__(
        self,
        width: int,
        height: int,
        n_cattle: int = 2,
        n_flies: int = 6,
        seed: int = 0,
    ):
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(seed)
        self.cattle: List[_Cattle] = []
        for _ in range(n_cattle):
            cx = self.rng.uniform(width * 0.25, width * 0.75)
            cy = self.rng.uniform(height * 0.4, height * 0.7)
            self.cattle.append(_Cattle(cx, cy, width * 0.12, height * 0.09))
        self.flies: List[Fly] = []
        for _ in range(n_flies):
            self._spawn_fly()
        self.person: Optional[Tuple[float, float, float, float]] = None
        self.kills = 0

    def _spawn_fly(self) -> None:
        host = int(self.rng.integers(0, len(self.cattle))) if self.cattle else 0
        c = self.cattle[host] if self.cattle else _Cattle(self.w / 2, self.h / 2, 40, 40)
        x = c.cx + self.rng.uniform(-c.w / 2, c.w / 2)
        y = c.cy + self.rng.uniform(-c.h / 2, c.h / 2)
        self.flies.append(Fly(x=x, y=y, host=host))

    def add_person(self, cx: Optional[float] = None, cy: Optional[float] = None) -> None:
        cx = cx if cx is not None else self.w * 0.5
        cy = cy if cy is not None else self.h * 0.5
        pw, ph = self.w * 0.06, self.h * 0.30
        self.person = (cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2)

    def remove_person(self) -> None:
        self.person = None

    def kill_fly_at(self, x: float, y: float, radius: float = 14.0) -> bool:
        """Mark the nearest living fly within radius as killed (sim of a hit)."""
        best, best_d = None, radius
        for f in self.flies:
            if not f.alive:
                continue
            d = ((f.x - x) ** 2 + (f.y - y) ** 2) ** 0.5
            if d <= best_d:
                best, best_d = f, d
        if best is not None:
            best.alive = False
            self.kills += 1
            return True
        return False

    def alive_flies(self) -> int:
        return sum(1 for f in self.flies if f.alive)

    def _advance(self) -> None:
        # Cattle drift slowly; flies random-walk near their host.
        for c in self.cattle:
            c.cx += float(self.rng.uniform(-0.4, 0.4))
            c.cy += float(self.rng.uniform(-0.2, 0.2))
        for f in self.flies:
            if not f.alive:
                continue
            f.vx = 0.7 * f.vx + float(self.rng.uniform(-1.2, 1.2))
            f.vy = 0.7 * f.vy + float(self.rng.uniform(-1.2, 1.2))
            f.x += f.vx
            f.y += f.vy
            # Tether to host cow.
            if self.cattle:
                c = self.cattle[f.host % len(self.cattle)]
                f.x = float(np.clip(f.x, c.cx - c.w, c.cx + c.w))
                f.y = float(np.clip(f.y, c.cy - c.h, c.cy + c.h))

    def _paint_box(self, img, box, color) -> None:
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, x2 = max(0, x1), min(self.w, x2)
        y1, y2 = max(0, y1), min(self.h, y2)
        if x2 > x1 and y2 > y1:
            img[y1:y2, x1:x2] = color

    def inject(self, img, frame_index: int) -> dict:
        """Advance the scene, paint onto img, return ground-truth detections."""
        self._advance()
        detections = []

        for c in self.cattle:
            box = (c.cx - c.w / 2, c.cy - c.h / 2, c.cx + c.w / 2, c.cy + c.h / 2)
            self._paint_box(img, box, (60, 75, 110))  # brown (BGR)
            detections.append({"label": "cattle", "bbox": box, "confidence": 0.95})

        for f in self.flies:
            if not f.alive:
                continue
            r = 3
            box = (f.x - r, f.y - r, f.x + r, f.y + r)
            self._paint_box(img, box, (20, 20, 20))  # dark speck
            detections.append({"label": "horn_fly", "bbox": box, "confidence": 0.82})

        if self.person is not None:
            self._paint_box(img, self.person, (200, 180, 170))  # pale (BGR)
            detections.append({"label": "person", "bbox": self.person, "confidence": 0.97})

        return {"detections": detections, "kills": self.kills, "alive_flies": self.alive_flies()}

"""Targeting: convert a pixel target into gimbal pan/tilt and estimate range.

Uses a pinhole camera model. The camera/laser are assumed boresighted on the
gimbal (a calibration offset can be added). Range is estimated from drone
altitude and the look-down geometry when no rangefinder is present; a real rig
should feed a laser/ToF rangefinder into ``range_m`` directly (more accurate and
required for the NOHD range interlock).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from ..types import Track


class TargetingSolver:
    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        pan_offset_deg: float = 0.0,
        tilt_offset_deg: float = 0.0,
        lead_gain: float = 1.0,
    ):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.pan_offset = pan_offset_deg
        self.tilt_offset = tilt_offset_deg
        self.lead_gain = lead_gain

    def pixel_to_angles(self, u: float, v: float) -> Tuple[float, float]:
        """Pixel (u,v) -> (pan_deg, tilt_deg) in the gimbal/camera frame.

        +pan is to the right (+x), +tilt is up. Camera looks along +Z.
        """
        x = (u - self.cx) / self.fx
        y = (v - self.cy) / self.fy
        pan = math.degrees(math.atan2(x, 1.0)) + self.pan_offset
        tilt = math.degrees(math.atan2(-y, math.sqrt(1.0 + x * x))) + self.tilt_offset
        return pan, tilt

    def solve(self, track: Track) -> Tuple[float, float]:
        """Aim point for a track, applying velocity lead (px/frame)."""
        cx, cy = track.bbox.center()
        vx, vy = track.velocity
        u = cx + self.lead_gain * vx
        v = cy + self.lead_gain * vy
        return self.pixel_to_angles(u, v)

    def estimate_range(
        self,
        track: Track,
        altitude_m: Optional[float],
        ground_target: bool = True,
    ) -> Optional[float]:
        """Estimate slant range to a target on/near the ground.

        For a near-nadir aerial view, slant range ≈ altitude / cos(tilt). Returns
        None if altitude is unknown (range interlock then fails safe).
        """
        if altitude_m is None or altitude_m <= 0:
            return None
        _, tilt = self.solve(track)
        # tilt measured from boresight; nadir-looking payload -> small tilt.
        ang = math.radians(min(abs(tilt), 80.0))
        if ground_target:
            return altitude_m / max(math.cos(ang), 1e-3)
        return altitude_m

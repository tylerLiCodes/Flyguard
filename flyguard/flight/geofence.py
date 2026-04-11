"""Polygon geofence + altitude band with breach detection.

Point-in-polygon via ray casting on lat/lon directly (adequate at farm scale).
A breach (horizontal or vertical) is a hard failsafe condition consumed by the
orchestrator (-> RTL) and by the laser interlocks (-> inhibit fire).
"""

from __future__ import annotations

from typing import List, Tuple

from ..config import GeofenceConfig


class Geofence:
    def __init__(self, cfg: GeofenceConfig):
        self.cfg = cfg
        self._poly: List[Tuple[float, float]] = [(p.lat, p.lon) for p in cfg.polygon]

    def centroid(self) -> Tuple[float, float]:
        n = len(self._poly)
        return (sum(p[0] for p in self._poly) / n, sum(p[1] for p in self._poly) / n)

    def contains(self, lat: float, lon: float) -> bool:
        """Ray-casting point-in-polygon. (lat ~ y, lon ~ x)."""
        inside = False
        n = len(self._poly)
        j = n - 1
        for i in range(n):
            yi, xi = self._poly[i]
            yj, xj = self._poly[j]
            if ((xi > lon) != (xj > lon)) and (
                lat < (yj - yi) * (lon - xi) / (xj - xi + 1e-15) + yi
            ):
                inside = not inside
            j = i
        return inside

    def altitude_ok(self, altitude_m: float) -> bool:
        return self.cfg.min_altitude_m <= altitude_m <= self.cfg.max_altitude_m

    def within(self, lat: float, lon: float, altitude_m: float) -> bool:
        return self.contains(lat, lon) and self.altitude_ok(altitude_m)

    def breach_reason(self, lat: float, lon: float, altitude_m: float) -> str | None:
        if not self.contains(lat, lon):
            return "horizontal_geofence_breach"
        if altitude_m < self.cfg.min_altitude_m:
            return "below_min_altitude"
        if altitude_m > self.cfg.max_altitude_m:
            return "above_max_altitude"
        return None

    def bounds(self) -> Tuple[float, float, float, float]:
        """(min_lat, min_lon, max_lat, max_lon)."""
        lats = [p[0] for p in self._poly]
        lons = [p[1] for p in self._poly]
        return min(lats), min(lons), max(lats), max(lons)

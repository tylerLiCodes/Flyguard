"""Patrol path generation over the geofenced pasture.

Two patterns:
  * ``lawnmower`` — boustrophedon lanes covering the polygon's bounding box,
    spaced ``lane_spacing_m`` apart, clipped to points inside the polygon.
  * ``perimeter`` — follow the polygon boundary.

Waypoints are (lat, lon, alt). Distances are converted via the local
equirectangular helpers in ``hal.flight``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

from ..config import GeofenceConfig, PatrolConfig
from ..hal.flight import latlon_to_meters, meters_to_latlon
from .geofence import Geofence


@dataclass
class Waypoint:
    lat: float
    lon: float
    alt: float
    scan: bool = False  # hold-and-scan here


@dataclass
class PatrolPlan:
    waypoints: List[Waypoint] = field(default_factory=list)
    pattern: str = "lawnmower"

    def __len__(self) -> int:
        return len(self.waypoints)


def generate_patrol(geofence_cfg: GeofenceConfig, patrol: PatrolConfig) -> PatrolPlan:
    gf = Geofence(geofence_cfg)
    ref_lat, ref_lon = gf.centroid()
    alt = patrol.cruise_altitude_m

    if patrol.pattern == "perimeter":
        wps = [
            Waypoint(p.lat, p.lon, alt, scan=True) for p in geofence_cfg.polygon
        ]
        # Close the loop.
        wps.append(Waypoint(geofence_cfg.polygon[0].lat, geofence_cfg.polygon[0].lon, alt))
        return PatrolPlan(waypoints=wps, pattern="perimeter")

    # Lawnmower: work in local meters relative to centroid.
    min_lat, min_lon, max_lat, max_lon = gf.bounds()
    # Corner offsets in meters.
    x_min, y_min = latlon_to_meters(ref_lat, ref_lon, min_lat, min_lon)
    x_max, y_max = latlon_to_meters(ref_lat, ref_lon, max_lat, max_lon)
    x_lo, x_hi = min(x_min, x_max), max(x_min, x_max)
    y_lo, y_hi = min(y_min, y_max), max(y_min, y_max)

    spacing = patrol.lane_spacing_m
    wps: List[Waypoint] = []
    y = y_lo
    flip = False
    lane = 0
    while y <= y_hi + 1e-6:
        xs = [x_hi, x_lo] if flip else [x_lo, x_hi]
        for x in xs:
            lat, lon = meters_to_latlon(ref_lat, ref_lon, x, y)
            if gf.contains(lat, lon):
                wps.append(Waypoint(lat, lon, alt, scan=True))
        flip = not flip
        y += spacing
        lane += 1

    # Fallback: if the polygon is small / no interior lane points landed, use centroid.
    if not wps:
        wps = [Waypoint(ref_lat, ref_lon, alt, scan=True)]
    return PatrolPlan(waypoints=wps, pattern="lawnmower")

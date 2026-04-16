"""Mission execution: drive a PatrolPlan through a FlightController.

Handles waypoint progression, hold-and-scan dwell at cattle clusters, and the
flight failsafes that always preempt patrol:
  * geofence breach  -> RTL
  * low battery      -> RTL
  * GPS loss         -> HOLD
  * link loss        -> RTL

The orchestrator ticks :meth:`PatrolRunner.step` each control cycle.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional

from ..config import FlightConfig
from ..hal.flight import FlightController, latlon_to_meters
from ..types import Telemetry
from .geofence import Geofence
from .patrol import PatrolPlan, Waypoint


class PatrolStatus(str, Enum):
    IDLE = "IDLE"
    EN_ROUTE = "EN_ROUTE"
    SCANNING = "SCANNING"
    FAILSAFE = "FAILSAFE"
    COMPLETE = "COMPLETE"


class PatrolRunner:
    def __init__(
        self,
        plan: PatrolPlan,
        geofence: Geofence,
        flight_cfg: FlightConfig,
        arrival_radius_m: float = 1.5,
    ):
        self.plan = plan
        self.gf = geofence
        self.cfg = flight_cfg
        self.arrival_radius_m = arrival_radius_m
        self.status = PatrolStatus.IDLE
        self.index = 0
        self._scan_elapsed = 0.0
        self.failsafe_reason: Optional[str] = None
        self.loops_completed = 0

    def current(self) -> Optional[Waypoint]:
        if not self.plan.waypoints:
            return None
        return self.plan.waypoints[self.index % len(self.plan.waypoints)]

    def _distance_to(self, tel: Telemetry, wp: Waypoint) -> float:
        dx, dy = latlon_to_meters(tel.lat, tel.lon, wp.lat, wp.lon)
        return math.hypot(dx, dy)

    def check_failsafe(self, tel: Telemetry) -> Optional[str]:
        if not tel.gps_ok:
            return "gps_loss"
        if not tel.link_ok:
            return "link_loss"
        if tel.battery_pct <= self.cfg.low_battery_rtl_pct:
            return "low_battery"
        if tel.in_air and self.gf.breach_reason(tel.lat, tel.lon, tel.altitude_m):
            return self.gf.breach_reason(tel.lat, tel.lon, tel.altitude_m)
        return None

    async def step(self, flight: FlightController, dt: float, scan_dwell_s: float) -> PatrolStatus:
        tel = flight.telemetry()

        # Failsafes preempt everything.
        reason = self.check_failsafe(tel)
        if reason:
            self.failsafe_reason = reason
            self.status = PatrolStatus.FAILSAFE
            if reason == "gps_loss":
                await flight.hold()
            else:
                await flight.return_to_launch()
            return self.status

        wp = self.current()
        if wp is None:
            self.status = PatrolStatus.COMPLETE
            return self.status

        dist = self._distance_to(tel, wp)
        if dist > self.arrival_radius_m:
            self.status = PatrolStatus.EN_ROUTE
            self._scan_elapsed = 0.0
            await flight.goto(wp.lat, wp.lon, wp.alt)
            return self.status

        # Arrived. Hold-and-scan if requested.
        if wp.scan and self._scan_elapsed < scan_dwell_s:
            self.status = PatrolStatus.SCANNING
            self._scan_elapsed += dt
            await flight.hold()
            return self.status

        # Advance to next waypoint.
        self._scan_elapsed = 0.0
        self.index += 1
        if self.index >= len(self.plan.waypoints):
            self.index = 0
            self.loops_completed += 1
        self.status = PatrolStatus.EN_ROUTE
        return self.status

"""Flight controller abstraction (async, MAVSDK-shaped).

`MavsdkFlight` wraps MAVSDK-Python and works identically against PX4 SITL and a
real Pixhawk. `SimFlight` is a dependency-free kinematic quadrotor model that
implements the same interface, so the whole patrol/engage loop runs without
MAVSDK, PX4, or Gazebo installed.

Geographic math uses a local equirectangular approximation around the geofence
centroid — fine for farm-scale (sub-km) distances.
"""

from __future__ import annotations

import abc
import asyncio
import math
from typing import List, Optional, Tuple

from ..config import FlightConfig
from ..types import FlightMode, Telemetry

EARTH_R = 6_378_137.0  # meters


def meters_to_latlon(ref_lat: float, ref_lon: float, dx_m: float, dy_m: float) -> Tuple[float, float]:
    """Offset (east=dx, north=dy) meters from a reference lat/lon -> lat/lon."""
    dlat = (dy_m / EARTH_R) * (180.0 / math.pi)
    dlon = (dx_m / (EARTH_R * math.cos(math.radians(ref_lat)))) * (180.0 / math.pi)
    return ref_lat + dlat, ref_lon + dlon


def latlon_to_meters(ref_lat: float, ref_lon: float, lat: float, lon: float) -> Tuple[float, float]:
    """Lat/lon -> (east, north) meters relative to reference."""
    dx = math.radians(lon - ref_lon) * EARTH_R * math.cos(math.radians(ref_lat))
    dy = math.radians(lat - ref_lat) * EARTH_R
    return dx, dy


class FlightController(abc.ABC):
    @abc.abstractmethod
    async def connect(self) -> None: ...

    @abc.abstractmethod
    async def arm(self) -> None: ...

    @abc.abstractmethod
    async def disarm(self) -> None: ...

    @abc.abstractmethod
    async def takeoff(self, altitude_m: float) -> None: ...

    @abc.abstractmethod
    async def goto(self, lat: float, lon: float, altitude_m: float) -> None:
        """Command the vehicle toward a waypoint (non-blocking)."""

    @abc.abstractmethod
    async def hold(self) -> None: ...

    @abc.abstractmethod
    async def return_to_launch(self) -> None: ...

    @abc.abstractmethod
    async def land(self) -> None: ...

    @abc.abstractmethod
    def telemetry(self) -> Telemetry: ...

    @abc.abstractmethod
    async def update(self, dt: float) -> None:
        """Advance internal model (sim) / refresh telemetry (real)."""


class SimFlight(FlightController):
    """First-order kinematic quad. Moves toward the active waypoint at cruise
    speed, models battery drain, and supports RTL/land."""

    def __init__(self, cfg: FlightConfig, home: Tuple[float, float], cruise_speed: float = 3.0):
        self.cfg = cfg
        self._home = home
        self._cruise = cruise_speed
        self._t = Telemetry(lat=home[0], lon=home[1], altitude_m=0.0, mode=FlightMode.ON_GROUND)
        self._target: Optional[Tuple[float, float, float]] = None  # lat, lon, alt
        self._rtl = False

    async def connect(self) -> None:
        self._t.gps_ok = True
        self._t.link_ok = True

    async def arm(self) -> None:
        self._t.armed = True

    async def disarm(self) -> None:
        self._t.armed = False
        self._t.in_air = False
        self._t.mode = FlightMode.ON_GROUND

    async def takeoff(self, altitude_m: float) -> None:
        self._t.in_air = True
        self._t.mode = FlightMode.TAKEOFF
        self._target = (self._t.lat, self._t.lon, altitude_m)

    async def goto(self, lat: float, lon: float, altitude_m: float) -> None:
        self._target = (lat, lon, altitude_m)
        self._t.mode = FlightMode.MISSION

    async def hold(self) -> None:
        self._target = (self._t.lat, self._t.lon, self._t.altitude_m)
        self._t.mode = FlightMode.HOLD

    async def return_to_launch(self) -> None:
        self._rtl = True
        self._t.mode = FlightMode.RTL
        self._target = (self._home[0], self._home[1], self.cfg.takeoff_altitude_m)

    async def land(self) -> None:
        self._t.mode = FlightMode.LANDING
        self._target = (self._t.lat, self._t.lon, 0.0)

    def telemetry(self) -> Telemetry:
        return self._t

    async def update(self, dt: float) -> None:
        if not self._t.armed:
            return
        # Battery drain (faster while in air).
        drain = (0.20 if self._t.in_air else 0.02) * dt
        self._t.battery_pct = max(0.0, self._t.battery_pct - drain)
        if self._target is None:
            return
        tlat, tlon, talt = self._target
        # Vertical move.
        dz = talt - self._t.altitude_m
        vstep = min(abs(dz), 2.0 * dt) * (1 if dz >= 0 else -1)
        self._t.altitude_m = max(0.0, self._t.altitude_m + vstep)
        # Horizontal move.
        dx, dy = latlon_to_meters(self._t.lat, self._t.lon, tlat, tlon)
        dist = math.hypot(dx, dy)
        if dist > 1e-6:
            step = min(dist, self._cruise * dt)
            ux, uy = dx / dist, dy / dist
            nlat, nlon = meters_to_latlon(self._t.lat, self._t.lon, ux * step, uy * step)
            self._t.lat, self._t.lon = nlat, nlon
            self._t.heading_deg = (math.degrees(math.atan2(ux, uy))) % 360.0
            self._t.groundspeed_mps = step / dt if dt > 0 else 0.0
        else:
            self._t.groundspeed_mps = 0.0
        # Arrival bookkeeping.
        arrived = dist < 0.5 and abs(dz) < 0.3
        if arrived:
            if self._t.mode == FlightMode.LANDING:
                self._t.in_air = False
                self._t.armed = False
                self._t.mode = FlightMode.ON_GROUND
            elif self._t.mode == FlightMode.RTL:
                await self.land()
            elif self._t.mode == FlightMode.TAKEOFF:
                self._t.mode = FlightMode.HOLD


class MavsdkFlight(FlightController):
    """MAVSDK-Python adapter — PX4 SITL or real Pixhawk (optional dep)."""

    def __init__(self, cfg: FlightConfig, home: Tuple[float, float]):
        self.cfg = cfg
        self._home = home
        self._t = Telemetry(lat=home[0], lon=home[1])
        self._system = None
        self._tasks: List[asyncio.Task] = []

    async def connect(self) -> None:
        try:
            from mavsdk import System  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "MAVSDK is required for the 'mavsdk' flight adapter. "
                "Install with: pip install 'flyguard[flight]', or use flight.adapter=sim."
            ) from e
        self._system = System()
        await self._system.connect(system_address=self.cfg.connection_url)
        async for state in self._system.core.connection_state():  # pragma: no cover
            if state.is_connected:
                break
        self._tasks.append(asyncio.create_task(self._poll_telemetry()))

    async def _poll_telemetry(self) -> None:  # pragma: no cover - needs MAVSDK
        assert self._system is not None
        async for pos in self._system.telemetry.position():
            self._t.lat = pos.latitude_deg
            self._t.lon = pos.longitude_deg
            self._t.altitude_m = pos.relative_altitude_m

    async def arm(self) -> None:  # pragma: no cover
        await self._system.action.arm()
        self._t.armed = True

    async def disarm(self) -> None:  # pragma: no cover
        await self._system.action.disarm()
        self._t.armed = False

    async def takeoff(self, altitude_m: float) -> None:  # pragma: no cover
        await self._system.action.set_takeoff_altitude(altitude_m)
        await self._system.action.takeoff()
        self._t.in_air = True

    async def goto(self, lat: float, lon: float, altitude_m: float) -> None:  # pragma: no cover
        await self._system.action.goto_location(lat, lon, altitude_m, float("nan"))

    async def hold(self) -> None:  # pragma: no cover
        await self._system.action.hold()

    async def return_to_launch(self) -> None:  # pragma: no cover
        await self._system.action.return_to_launch()
        self._t.mode = FlightMode.RTL

    async def land(self) -> None:  # pragma: no cover
        await self._system.action.land()
        self._t.mode = FlightMode.LANDING

    def telemetry(self) -> Telemetry:
        return self._t

    async def update(self, dt: float) -> None:  # pragma: no cover
        # Telemetry is updated by the background poll task.
        await asyncio.sleep(0)


class DjiFlight(FlightController):
    """DJI Enterprise adapter — the primary real-drone platform.

    DJI aircraft (e.g. Matrice 350/30 RTK, Mavic 3 Enterprise) do NOT speak
    MAVLink natively. Two supported integration paths:

      1. **DJI->MAVLink bridge** (recommended for reuse): run a bridge that
         exposes the DJI flight state as MAVLink (e.g. a Payload-SDK onboard app
         that translates, or an open bridge). Set ``flight.dji_bridge_url`` and
         this adapter delegates to the MAVSDK path against that endpoint, so all
         mission/geofence/failsafe logic is reused unchanged.

      2. **Onboard DJI PSDK app**: a Payload-SDK C++/Linux app on the companion
         computer commands waypoint missions directly. Implement those calls in
         the methods below (left as integration points).

    Without a bridge URL configured, construction raises with guidance rather
    than silently pretending to fly — mirroring the other real adapters.
    """

    def __init__(self, cfg: FlightConfig, home: Tuple[float, float]):
        self.cfg = cfg
        self._home = home
        bridge = cfg.dji_bridge_url
        if not bridge:
            raise RuntimeError(
                "DJI flight adapter requires either a DJI->MAVLink bridge "
                "(set flight.dji_bridge_url, e.g. 'udp://:14540') or an onboard "
                "DJI Payload SDK app. See docs/HARDWARE.md. For software-only "
                "testing use flight.adapter='sim'."
            )
        # Delegate to the MAVSDK adapter pointed at the bridge endpoint.
        bridged = FlightConfig(
            adapter="mavsdk",
            connection_url=bridge,
            takeoff_altitude_m=cfg.takeoff_altitude_m,
            low_battery_rtl_pct=cfg.low_battery_rtl_pct,
        )
        self._inner = MavsdkFlight(bridged, home)

    async def connect(self) -> None:  # pragma: no cover - needs bridge/SDK
        await self._inner.connect()

    async def arm(self) -> None:  # pragma: no cover
        await self._inner.arm()

    async def disarm(self) -> None:  # pragma: no cover
        await self._inner.disarm()

    async def takeoff(self, altitude_m: float) -> None:  # pragma: no cover
        await self._inner.takeoff(altitude_m)

    async def goto(self, lat: float, lon: float, altitude_m: float) -> None:  # pragma: no cover
        await self._inner.goto(lat, lon, altitude_m)

    async def hold(self) -> None:  # pragma: no cover
        await self._inner.hold()

    async def return_to_launch(self) -> None:  # pragma: no cover
        await self._inner.return_to_launch()

    async def land(self) -> None:  # pragma: no cover
        await self._inner.land()

    def telemetry(self) -> Telemetry:  # pragma: no cover
        return self._inner.telemetry()

    async def update(self, dt: float) -> None:  # pragma: no cover
        await self._inner.update(dt)


def build_flight_controller(
    cfg: FlightConfig, home: Tuple[float, float], cruise_speed: float = 3.0
) -> FlightController:
    if cfg.adapter == "sim":
        return SimFlight(cfg, home, cruise_speed=cruise_speed)
    if cfg.adapter == "dji":
        return DjiFlight(cfg, home)
    if cfg.adapter == "mavsdk":
        return MavsdkFlight(cfg, home)
    raise ValueError(f"Unknown flight adapter: {cfg.adapter}")

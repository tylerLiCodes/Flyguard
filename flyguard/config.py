"""Typed, validated configuration for the entire Flyguard system.

All runtime knobs live here as pydantic models so that a malformed config is
rejected loudly at startup rather than causing undefined behavior mid-flight —
which, for a laser system, is a safety property, not a convenience.

Load with :func:`load_config`. Safety limits in :class:`SafetyConfig` are
clamped to conservative maxima regardless of what the YAML requests.
"""

from __future__ import annotations

import pathlib
from typing import List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# --- Hard ceilings the config can never exceed (defense in depth) -------------
# These are *software* limits; real hardware must enforce its own. A fly is
# neutralized with very short, low-energy pulses; we cap aggressively.
MAX_LASER_POWER_W = 1.0          # absolute software ceiling, watts
MAX_DWELL_MS = 120.0             # absolute software ceiling for a single pulse
MAX_DUTY_CYCLE = 0.10            # fraction of time the laser may be emitting
MIN_SAFE_RANGE_M = 0.30         # never fire closer than this


class GeoPoint(BaseModel):
    """A WGS84 latitude/longitude point (decimal degrees)."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class GeofenceConfig(BaseModel):
    """Polygon geofence plus altitude band. Breach -> failsafe (RTL)."""

    polygon: List[GeoPoint] = Field(..., min_length=3)
    min_altitude_m: float = Field(2.0, ge=0.0)
    max_altitude_m: float = Field(30.0, gt=0.0)

    @model_validator(mode="after")
    def _check_alt(self) -> "GeofenceConfig":
        if self.max_altitude_m <= self.min_altitude_m:
            raise ValueError("max_altitude_m must be greater than min_altitude_m")
        return self


class PatrolConfig(BaseModel):
    pattern: Literal["perimeter", "lawnmower"] = "lawnmower"
    cruise_altitude_m: float = Field(8.0, gt=0.0)
    cruise_speed_mps: float = Field(3.0, gt=0.0, le=15.0)
    lane_spacing_m: float = Field(6.0, gt=0.0)
    scan_dwell_s: float = Field(4.0, ge=0.0)  # hold-and-scan at each cattle cluster


class CameraConfig(BaseModel):
    source: Literal["sim", "video", "gstreamer", "rtsp"] = "sim"
    # For sim/video sources:
    path: Optional[str] = None
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    fps: float = Field(30.0, gt=0.0)
    # Pinhole intrinsics (px). If omitted, derived from fov_deg.
    fx: Optional[float] = None
    fy: Optional[float] = None
    cx: Optional[float] = None
    cy: Optional[float] = None
    horizontal_fov_deg: float = Field(70.0, gt=0.0, lt=180.0)


class DetectorConfig(BaseModel):
    backend: Literal["mock", "pytorch", "onnx", "tensorrt"] = "mock"
    model_path: Optional[str] = None
    confidence_threshold: float = Field(0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(0.5, ge=0.0, le=1.0)
    imgsz: int = Field(1280, gt=0)
    # Class names must include the targetable + protected classes.
    classes: List[str] = Field(
        default_factory=lambda: ["horn_fly", "cattle", "person", "other_insect"]
    )

    @model_validator(mode="after")
    def _require_classes(self) -> "DetectorConfig":
        for required in ("horn_fly", "cattle", "person"):
            if required not in self.classes:
                raise ValueError(f"detector.classes must contain '{required}'")
        return self


class GimbalConfig(BaseModel):
    adapter: Literal["sim", "serial"] = "sim"
    port: Optional[str] = None
    baud: int = 115200
    pan_min_deg: float = -90.0
    pan_max_deg: float = 90.0
    tilt_min_deg: float = -90.0
    tilt_max_deg: float = 30.0
    max_rate_dps: float = Field(120.0, gt=0.0)  # max slew rate
    settle_tolerance_deg: float = Field(0.5, gt=0.0)


class LaserConfig(BaseModel):
    # 'sim' is the only adapter that emits. 'real' is gated/disabled.
    adapter: Literal["sim", "real"] = "sim"
    power_w: float = Field(0.3, gt=0.0)
    dwell_ms: float = Field(40.0, gt=0.0)
    cooldown_ms: float = Field(400.0, ge=0.0)
    wavelength_nm: float = Field(450.0, gt=0.0)

    @model_validator(mode="after")
    def _clamp(self) -> "LaserConfig":
        if self.power_w > MAX_LASER_POWER_W:
            raise ValueError(
                f"laser.power_w {self.power_w} exceeds software ceiling {MAX_LASER_POWER_W} W"
            )
        if self.dwell_ms > MAX_DWELL_MS:
            raise ValueError(
                f"laser.dwell_ms {self.dwell_ms} exceeds software ceiling {MAX_DWELL_MS} ms"
            )
        return self


class SafetyConfig(BaseModel):
    """Interlock thresholds. Conservative defaults; clamped to ceilings."""

    target_confidence: float = Field(0.55, ge=0.0, le=1.0)
    # No-fire margin (px) around any protected entity (cattle/person/face/eye).
    protected_margin_px: float = Field(60.0, ge=0.0)
    # Disallow firing if a target is within this many px of a cattle head/eye region.
    cattle_eye_exclusion_px: float = Field(120.0, ge=0.0)
    min_range_m: float = Field(0.8, ge=MIN_SAFE_RANGE_M)
    max_range_m: float = Field(6.0, gt=0.0)
    max_duty_cycle: float = Field(0.05, gt=0.0, le=MAX_DUTY_CYCLE)
    # Dead-man heartbeat must refresh at least this often or firing inhibits.
    deadman_timeout_s: float = Field(0.5, gt=0.0)
    # Gimbal must be settled within tolerance for this long before fire.
    aim_settle_s: float = Field(0.15, ge=0.0)
    # Require a hardware arming key/jumper to be present (simulated true in sim).
    require_hardware_key: bool = True

    @model_validator(mode="after")
    def _check(self) -> "SafetyConfig":
        if self.max_range_m <= self.min_range_m:
            raise ValueError("safety.max_range_m must exceed min_range_m")
        return self


class FlightConfig(BaseModel):
    # 'dji' is the primary real-drone platform (DJI Enterprise via Payload SDK or
    # a DJI->MAVLink bridge). 'mavsdk' drives PX4/Pixhawk or PX4 SITL. 'sim' is
    # the dependency-free built-in simulator.
    adapter: Literal["sim", "dji", "mavsdk"] = "sim"
    connection_url: str = "udp://:14540"  # PX4 SITL default; or DJI bridge endpoint
    # Optional DJI->MAVLink bridge endpoint. When set, the 'dji' adapter speaks
    # MAVLink to the bridge; otherwise it expects an onboard DJI PSDK app.
    dji_bridge_url: Optional[str] = None
    takeoff_altitude_m: float = Field(8.0, gt=0.0)
    low_battery_rtl_pct: float = Field(25.0, ge=0.0, le=100.0)


class GCSConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(8000, gt=0, lt=65536)


class FlyguardConfig(BaseModel):
    """Top-level system configuration."""

    farm_name: str = "Unnamed Pasture"
    geofence: GeofenceConfig
    patrol: PatrolConfig = Field(default_factory=PatrolConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    gimbal: GimbalConfig = Field(default_factory=GimbalConfig)
    laser: LaserConfig = Field(default_factory=LaserConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    flight: FlightConfig = Field(default_factory=FlightConfig)
    gcs: GCSConfig = Field(default_factory=GCSConfig)

    @model_validator(mode="after")
    def _cross_checks(self) -> "FlyguardConfig":
        # Patrol cruise altitude must sit inside the geofence altitude band.
        if not (
            self.geofence.min_altitude_m
            <= self.patrol.cruise_altitude_m
            <= self.geofence.max_altitude_m
        ):
            raise ValueError(
                "patrol.cruise_altitude_m must lie within the geofence altitude band"
            )
        return self

    def intrinsics(self) -> Tuple[float, float, float, float]:
        """Return (fx, fy, cx, cy), derived from FOV if not explicitly set."""
        import math

        cx = self.camera.cx if self.camera.cx is not None else self.camera.width / 2.0
        cy = self.camera.cy if self.camera.cy is not None else self.camera.height / 2.0
        if self.camera.fx is not None and self.camera.fy is not None:
            return self.camera.fx, self.camera.fy, cx, cy
        fov = math.radians(self.camera.horizontal_fov_deg)
        fx = (self.camera.width / 2.0) / math.tan(fov / 2.0)
        fy = fx  # assume square pixels
        return fx, fy, cx, cy


def load_config(path: str | pathlib.Path) -> FlyguardConfig:
    """Load and validate a Flyguard YAML config."""
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    return FlyguardConfig.model_validate(data)


def default_config() -> FlyguardConfig:
    """A minimal valid config (a small square pasture) for tests/selftest.

    Altitudes/ranges are chosen so a low-altitude engage pass sits inside the
    laser range interlock window (engage at ~4 m, NOHD-aware max range 8 m).
    """
    return FlyguardConfig(
        farm_name="Demo Pasture",
        geofence=GeofenceConfig(
            polygon=[
                GeoPoint(lat=37.0000, lon=-122.0000),
                GeoPoint(lat=37.0000, lon=-121.9990),
                GeoPoint(lat=37.0010, lon=-121.9990),
                GeoPoint(lat=37.0010, lon=-122.0000),
            ],
            min_altitude_m=2.0,
            max_altitude_m=30.0,
        ),
        patrol=PatrolConfig(cruise_altitude_m=4.0),
        flight=FlightConfig(takeoff_altitude_m=4.0),
        safety=SafetyConfig(max_range_m=8.0),
    )

"""Geofence, patrol generation, and flight-sim / failsafe tests."""

import pytest

from flyguard.config import default_config
from flyguard.flight import Geofence, PatrolRunner, PatrolStatus, generate_patrol
from flyguard.hal.flight import SimFlight, latlon_to_meters, meters_to_latlon


def test_geofence_contains():
    cfg = default_config()
    gf = Geofence(cfg.geofence)
    clat, clon = gf.centroid()
    assert gf.contains(clat, clon)
    assert not gf.contains(clat + 1.0, clon)  # far outside


def test_geofence_altitude_band():
    cfg = default_config()
    gf = Geofence(cfg.geofence)
    assert gf.altitude_ok(10.0)
    assert not gf.altitude_ok(0.0)
    assert not gf.altitude_ok(1000.0)
    assert gf.breach_reason(*gf.centroid(), 1000.0) == "above_max_altitude"


def test_meters_roundtrip():
    lat, lon = 37.0, -122.0
    nlat, nlon = meters_to_latlon(lat, lon, 100.0, 50.0)
    dx, dy = latlon_to_meters(lat, lon, nlat, nlon)
    assert abs(dx - 100.0) < 1e-3
    assert abs(dy - 50.0) < 1e-3


def test_patrol_inside_geofence():
    cfg = default_config()
    plan = generate_patrol(cfg.geofence, cfg.patrol)
    gf = Geofence(cfg.geofence)
    assert len(plan) > 0
    for w in plan.waypoints:
        assert gf.contains(w.lat, w.lon)


async def test_sim_flight_takeoff_and_move():
    cfg = default_config()
    gf = Geofence(cfg.geofence)
    fc = SimFlight(cfg.flight, gf.centroid(), cruise_speed=5.0)
    await fc.connect()
    await fc.arm()
    await fc.takeoff(4.0)
    for _ in range(200):
        await fc.update(0.1)
    assert fc.telemetry().altitude_m >= 3.5
    assert fc.telemetry().in_air


async def test_low_battery_triggers_rtl():
    cfg = default_config()
    gf = Geofence(cfg.geofence)
    fc = SimFlight(cfg.flight, gf.centroid())
    await fc.connect(); await fc.arm(); await fc.takeoff(4.0)
    fc.telemetry().battery_pct = 10.0  # below 25% threshold
    plan = generate_patrol(cfg.geofence, cfg.patrol)
    runner = PatrolRunner(plan, gf, cfg.flight)
    status = await runner.step(fc, 0.1, scan_dwell_s=1.0)
    assert status == PatrolStatus.FAILSAFE
    assert runner.failsafe_reason == "low_battery"

"""FireControl state-machine tests: fires only when safe, E-STOP, cooldown, dead-man."""

import dataclasses

import pytest

from flyguard.config import GimbalConfig, LaserConfig, SafetyConfig
from flyguard.hal.gimbal import SimGimbal
from flyguard.hal.laser import SimLaser
from flyguard.laser import InterlockContext, InterlockManager
from flyguard.laser.firecontrol import EngagementRequest, FireControl, FireControlState


def make_fc():
    safety = SafetyConfig(max_range_m=8.0, aim_settle_s=0.0)
    laser_cfg = LaserConfig()
    laser = SimLaser(laser_cfg)
    gimbal = SimGimbal(GimbalConfig(max_rate_dps=10000))  # settles instantly
    ilm = InterlockManager(safety, laser_cfg)
    fc = FireControl(ilm, laser, gimbal, safety, laser_cfg)
    return fc, laser, safety


def safe_scene(safety):
    return InterlockContext(
        system_armed=True, within_geofence=True, protected_in_frame=False,
        target_label="horn_fly", target_confidence=0.9, target_clear_of_protected=True,
        target_clear_of_cattle_eye=True, range_m=2.0,
    )


def drive(fc, req, t0=0.0, dt=0.05, n=5):
    last = None
    t = t0
    for _ in range(n):
        t += dt
        fc.heartbeat(t)
        ev = fc.tick(t, dt, req)
        if ev is not None:
            last = ev
    return last


def test_fires_when_all_safe():
    fc, laser, safety = make_fc()
    fc.arm()
    req = EngagementRequest(track_id=1, pan_deg=0, tilt_deg=0, scene=safe_scene(safety))
    ev = drive(fc, req, n=6)
    assert ev is not None and ev.fired
    assert len(laser.pulses) >= 1


def test_disarmed_never_fires():
    fc, laser, safety = make_fc()
    # not armed
    req = EngagementRequest(track_id=1, pan_deg=0, tilt_deg=0, scene=safe_scene(safety))
    ev = drive(fc, req, n=6)
    assert (ev is None) or (not ev.fired)
    assert len(laser.pulses) == 0


def test_estop_forces_abort_and_hard_off():
    fc, laser, safety = make_fc()
    fc.arm()
    fc.estop()
    req = EngagementRequest(track_id=1, pan_deg=0, tilt_deg=0, scene=safe_scene(safety))
    drive(fc, req, n=6)
    assert fc.state == FireControlState.ABORT
    assert not laser.is_armed()
    assert len(laser.pulses) == 0


def test_stale_deadman_blocks_fire():
    fc, laser, safety = make_fc()
    fc.arm()
    req = EngagementRequest(track_id=1, pan_deg=0, tilt_deg=0, scene=safe_scene(safety))
    # Never heartbeat -> deadman is stale.
    t = 0.0
    for _ in range(6):
        t += 0.05
        fc.tick(t, 0.05, req)
    assert len(laser.pulses) == 0


def test_cooldown_limits_rate():
    fc, laser, safety = make_fc()
    fc.arm()
    req = EngagementRequest(track_id=1, pan_deg=0, tilt_deg=0, scene=safe_scene(safety))
    # Many ticks within one cooldown window should yield exactly one pulse.
    t = 0.0
    fires = 0
    for _ in range(8):  # cooldown 400ms, dt 50ms -> 8 ticks < 1 cooldown after first
        t += 0.05
        fc.heartbeat(t)
        ev = fc.tick(t, 0.05, req)
        if ev and ev.fired:
            fires += 1
    assert fires == 1


def test_person_in_frame_blocks_even_if_armed():
    fc, laser, safety = make_fc()
    fc.arm()
    scene = dataclasses.replace(safe_scene(safety), protected_in_frame=True)
    req = EngagementRequest(track_id=1, pan_deg=0, tilt_deg=0, scene=scene)
    drive(fc, req, n=6)
    assert len(laser.pulses) == 0

"""Audit hash-chain, config validation/clamping, laser-HAL gating, state machine."""

import pytest

from flyguard.config import (
    FlyguardConfig, GeofenceConfig, GeoPoint, LaserConfig, PatrolConfig, default_config,
)
from flyguard.hal.laser import GatedRealLaser, SimLaser, build_laser
from flyguard.laser.audit import AuditLog
from flyguard.orchestrator.statemachine import IllegalTransition, SystemState, SystemStateMachine
from flyguard.types import FireEvent


# --- audit ----------------------------------------------------------------- #
def test_audit_chain_intact_and_tamper_detected():
    log = AuditLog()
    for i in range(5):
        log.record(FireEvent(timestamp=float(i), track_id=i, fired=bool(i % 2), reason="x"))
    assert log.verify()
    # Tamper with an interior record -> chain breaks.
    log.records[2]["reason"] = "tampered"
    assert not log.verify()


def test_audit_persists_and_reloads(tmp_path):
    p = tmp_path / "audit.jsonl"
    log = AuditLog(p)
    log.record(FireEvent(timestamp=1.0, track_id=1, fired=True, reason="fire"))
    log.record(FireEvent(timestamp=2.0, track_id=1, fired=False, reason="abort"))
    reloaded = AuditLog(p)
    assert len(reloaded.records) == 2
    assert reloaded.verify()
    assert reloaded.fire_count() == 1 and reloaded.abort_count() == 1


# --- config ---------------------------------------------------------------- #
def test_laser_power_clamped():
    with pytest.raises(Exception):
        LaserConfig(power_w=50.0)  # exceeds 1.0 W ceiling


def test_laser_dwell_clamped():
    with pytest.raises(Exception):
        LaserConfig(dwell_ms=10_000.0)


def test_cruise_altitude_must_be_in_band():
    with pytest.raises(Exception):
        FlyguardConfig(
            geofence=GeofenceConfig(
                polygon=[GeoPoint(lat=0, lon=0), GeoPoint(lat=0, lon=1), GeoPoint(lat=1, lon=1)],
                min_altitude_m=10.0, max_altitude_m=20.0,
            ),
            patrol=PatrolConfig(cruise_altitude_m=100.0),  # outside band
        )


def test_detector_requires_core_classes():
    from flyguard.config import DetectorConfig
    with pytest.raises(Exception):
        DetectorConfig(classes=["horn_fly"])  # missing cattle/person


# --- laser HAL gating ------------------------------------------------------- #
def test_sim_laser_is_default():
    assert isinstance(build_laser(LaserConfig(adapter="sim")), SimLaser)


def test_real_laser_is_disabled():
    with pytest.raises(RuntimeError):
        build_laser(LaserConfig(adapter="real"))


def test_sim_laser_fire_requires_arm():
    laser = SimLaser(LaserConfig())
    with pytest.raises(RuntimeError):
        laser.fire(0.3, 40, 0.0)
    laser.arm()
    pulse = laser.fire(0.3, 40, 0.0)
    assert pulse.power_w <= 0.3


# --- state machine ---------------------------------------------------------- #
def test_legal_transitions():
    sm = SystemStateMachine()
    sm.to(SystemState.ARM)
    sm.to(SystemState.PATROL)
    sm.to(SystemState.ENGAGE)
    sm.to(SystemState.PATROL)
    sm.to(SystemState.RTL)
    sm.to(SystemState.LAND)
    sm.to(SystemState.DISARM)
    sm.to(SystemState.DONE)


def test_illegal_transition_rejected():
    sm = SystemStateMachine()
    with pytest.raises(IllegalTransition):
        sm.to(SystemState.LAND)  # can't land from INIT


def test_estop_always_reachable():
    sm = SystemStateMachine()
    sm.to(SystemState.ARM)
    sm.to(SystemState.PATROL)
    sm.estop()
    assert sm.state == SystemState.ESTOP

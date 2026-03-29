"""Interlock unit tests — the most safety-critical coverage in the project."""

import dataclasses

import pytest

from flyguard.config import SafetyConfig, LaserConfig
from flyguard.laser import InterlockContext, InterlockManager


@pytest.fixture
def ilm():
    return InterlockManager(SafetyConfig(max_range_m=8.0), LaserConfig())


@pytest.fixture
def safe_ctx():
    s = SafetyConfig(max_range_m=8.0)
    return InterlockContext(
        system_armed=True, estop_active=False, hardware_key_present=True, laser_armed=True,
        within_geofence=True, protected_in_frame=False, target_label="horn_fly",
        target_confidence=0.9, target_clear_of_protected=True, target_clear_of_cattle_eye=True,
        range_m=(s.min_range_m + s.max_range_m) / 2, gimbal_settled=True,
        aim_settled_duration_s=s.aim_settle_s + 0.1, beam_on_target=True,
        duty_cycle=0.0, deadman_age_s=0.0,
    )


def test_default_deny_empty_context(ilm):
    res = ilm.evaluate(InterlockContext())
    assert not res.passed
    assert len(res.failed) > 5  # many interlocks block by default


def test_safe_context_authorizes(ilm, safe_ctx):
    res = ilm.evaluate(safe_ctx)
    assert res.passed, res.failed


@pytest.mark.parametrize("patch,expect_failed", [
    (dict(estop_active=True), "not_estop"),
    (dict(hardware_key_present=False), "hardware_key"),
    (dict(laser_armed=False), "laser_armed"),
    (dict(within_geofence=False), "within_geofence"),
    (dict(protected_in_frame=True), "no_protected_in_frame"),
    (dict(target_label="cattle"), "target_is_horn_fly"),
    (dict(target_label="person"), "target_is_horn_fly"),
    (dict(target_confidence=0.0), "target_confidence"),
    (dict(target_clear_of_protected=False), "target_clear_of_protected"),
    (dict(target_clear_of_cattle_eye=False), "target_clear_of_cattle_eye"),
    (dict(range_m=999.0), "range_window"),
    (dict(range_m=None), "range_window"),
    (dict(deadman_age_s=10.0), "deadman_fresh"),
    (dict(duty_cycle=0.99), "duty_cycle"),
])
def test_single_violation_blocks(ilm, safe_ctx, patch, expect_failed):
    ctx = dataclasses.replace(safe_ctx, **patch)
    res = ilm.evaluate(ctx)
    assert not res.passed, f"{patch} should have blocked fire"
    assert expect_failed in res.failed


def test_interlock_eval_error_fails_safe():
    # An interlock that raises must be treated as FAILED, never as a pass.
    def boom(ctx, s, l):
        raise ValueError("sensor fault")

    mgr = InterlockManager(SafetyConfig(), LaserConfig(), interlocks=[("boom", boom)])
    res = mgr.evaluate(InterlockContext())
    assert not res.passed
    assert "boom" in res.failed


def test_hardware_key_optional_when_disabled(safe_ctx):
    mgr = InterlockManager(SafetyConfig(max_range_m=8.0, require_hardware_key=False), LaserConfig())
    ctx = dataclasses.replace(safe_ctx, hardware_key_present=False)
    assert mgr.evaluate(ctx).passed

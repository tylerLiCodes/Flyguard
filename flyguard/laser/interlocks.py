"""Independent safety interlocks for laser emission. Default-deny.

The :class:`InterlockManager` evaluates a list of independent predicates against
an :class:`InterlockContext`. Emission is authorized **only if every interlock
passes**. Any error while evaluating an interlock is treated as a FAILURE
(fail-safe), never a pass.

Each interlock is small, pure, and individually unit-tested. This is the single
most safety-critical file in the project; keep it boring and explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from ..config import LaserConfig, SafetyConfig


@dataclass
class InterlockContext:
    """Everything the interlocks need to make a fire/no-fire decision."""

    # System / operator state
    system_armed: bool = False
    estop_active: bool = False
    hardware_key_present: bool = False

    # Geo / flight
    within_geofence: bool = False

    # Scene safety
    protected_in_frame: bool = True   # person/face/eye anywhere in frame -> inhibit
    target_label: Optional[str] = None
    target_confidence: float = 0.0
    target_clear_of_protected: bool = False  # no protected entity within margin of target
    target_clear_of_cattle_eye: bool = False

    # Geometry / actuation
    range_m: Optional[float] = None
    gimbal_settled: bool = False
    aim_settled_duration_s: float = 0.0
    beam_on_target: bool = False

    # Emitter / thermal
    duty_cycle: float = 0.0
    laser_armed: bool = False

    # Timing
    deadman_age_s: float = 1e9        # time since last heartbeat


@dataclass
class InterlockResult:
    passed: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    failed: List[str] = field(default_factory=list)

    @property
    def reason(self) -> str:
        if self.passed:
            return "all_interlocks_passed"
        return "interlock_failed:" + ",".join(self.failed)


# An interlock is a (name, predicate) pair. predicate(ctx, safety, laser) -> bool
Interlock = Callable[[InterlockContext, SafetyConfig, LaserConfig], bool]


def _il_system_armed(ctx, s, l):
    return ctx.system_armed is True


def _il_not_estop(ctx, s, l):
    return ctx.estop_active is False


def _il_hardware_key(ctx, s, l):
    # Only required if config demands it.
    return (not s.require_hardware_key) or (ctx.hardware_key_present is True)


def _il_laser_armed(ctx, s, l):
    return ctx.laser_armed is True


def _il_within_geofence(ctx, s, l):
    return ctx.within_geofence is True


def _il_no_protected_in_frame(ctx, s, l):
    return ctx.protected_in_frame is False


def _il_target_is_fly(ctx, s, l):
    return ctx.target_label == "horn_fly"


def _il_target_confidence(ctx, s, l):
    return ctx.target_confidence >= s.target_confidence


def _il_target_clear_of_protected(ctx, s, l):
    return ctx.target_clear_of_protected is True


def _il_target_clear_of_cattle_eye(ctx, s, l):
    return ctx.target_clear_of_cattle_eye is True


def _il_range_window(ctx, s, l):
    if ctx.range_m is None:
        return False  # unknown range -> fail safe
    return s.min_range_m <= ctx.range_m <= s.max_range_m


def _il_gimbal_settled(ctx, s, l):
    return ctx.gimbal_settled is True and ctx.aim_settled_duration_s >= s.aim_settle_s


def _il_beam_on_target(ctx, s, l):
    return ctx.beam_on_target is True


def _il_duty_cycle(ctx, s, l):
    return ctx.duty_cycle <= s.max_duty_cycle


def _il_deadman_fresh(ctx, s, l):
    return ctx.deadman_age_s <= s.deadman_timeout_s


# Order is informational; ALL must pass regardless. Naming is the audit key.
DEFAULT_INTERLOCKS: List[tuple[str, Interlock]] = [
    ("system_armed", _il_system_armed),
    ("not_estop", _il_not_estop),
    ("hardware_key", _il_hardware_key),
    ("laser_armed", _il_laser_armed),
    ("within_geofence", _il_within_geofence),
    ("no_protected_in_frame", _il_no_protected_in_frame),
    ("target_is_horn_fly", _il_target_is_fly),
    ("target_confidence", _il_target_confidence),
    ("target_clear_of_protected", _il_target_clear_of_protected),
    ("target_clear_of_cattle_eye", _il_target_clear_of_cattle_eye),
    ("range_window", _il_range_window),
    ("gimbal_settled", _il_gimbal_settled),
    ("beam_on_target", _il_beam_on_target),
    ("duty_cycle", _il_duty_cycle),
    ("deadman_fresh", _il_deadman_fresh),
]


class InterlockManager:
    """Evaluates all interlocks. Authorizes fire only if every one passes."""

    def __init__(
        self,
        safety: SafetyConfig,
        laser: LaserConfig,
        interlocks: Optional[List[tuple[str, Interlock]]] = None,
    ):
        self.safety = safety
        self.laser = laser
        self.interlocks = interlocks if interlocks is not None else list(DEFAULT_INTERLOCKS)

    def evaluate(self, ctx: InterlockContext) -> InterlockResult:
        checks: Dict[str, bool] = {}
        failed: List[str] = []
        for name, fn in self.interlocks:
            try:
                ok = bool(fn(ctx, self.safety, self.laser))
            except Exception:
                ok = False  # FAIL-SAFE: any evaluation error inhibits fire
            checks[name] = ok
            if not ok:
                failed.append(name)
        return InterlockResult(passed=len(failed) == 0, checks=checks, failed=failed)

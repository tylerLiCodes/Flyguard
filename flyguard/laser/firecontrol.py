"""Fire-control state machine — the only component permitted to fire the laser.

State flow:

    IDLE -> ACQUIRE -> TRACK -> SAFETY_CHECK -> AIM -> FIRE -> CONFIRM -> COOLDOWN
      ^                                                                      |
      +----------------------------------- ABORT <---------------------------+

ABORT is reachable from ANY state the instant an interlock fails (or E-STOP).
The machine owns the gimbal slew and the emitter; it computes the
actuator/timing portions of the interlock context itself (gimbal settle, aim
dwell, duty cycle, dead-man age) and merges the scene/system portion supplied
by the orchestrator. Every fire AND every abort is written to the audit log.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional, Tuple

from ..config import LaserConfig, SafetyConfig
from ..hal.gimbal import Gimbal
from ..hal.laser import LaserDevice
from ..types import FireEvent
from .audit import AuditLog
from .interlocks import InterlockContext, InterlockManager


class FireControlState(str, Enum):
    IDLE = "IDLE"
    ACQUIRE = "ACQUIRE"
    TRACK = "TRACK"
    SAFETY_CHECK = "SAFETY_CHECK"
    AIM = "AIM"
    FIRE = "FIRE"
    CONFIRM = "CONFIRM"
    COOLDOWN = "COOLDOWN"
    ABORT = "ABORT"


@dataclass
class EngagementRequest:
    """A candidate target handed to fire-control for one tick."""

    track_id: int
    pan_deg: float
    tilt_deg: float
    scene: InterlockContext   # scene/system fields filled by orchestrator
    range_m: Optional[float] = None


class FireControl:
    def __init__(
        self,
        interlock_mgr: InterlockManager,
        laser: LaserDevice,
        gimbal: Gimbal,
        safety: SafetyConfig,
        laser_cfg: LaserConfig,
        audit: Optional[AuditLog] = None,
        duty_window_s: float = 10.0,
    ):
        self.ilm = interlock_mgr
        self.laser = laser
        self.gimbal = gimbal
        self.safety = safety
        self.laser_cfg = laser_cfg
        self.audit = audit or AuditLog()
        self.state = FireControlState.IDLE

        self._last_heartbeat_t: float = float("-inf")
        self._emissions: Deque[Tuple[float, float]] = deque()  # (t, dwell_s)
        self._duty_window_s = duty_window_s
        self._aim_start_t: Optional[float] = None
        self._cooldown_until: float = 0.0
        self._estop = False
        self.last_result = None  # last InterlockResult (for GCS display)
        self._last_abort_key = None  # dedup repeated identical aborts in the log

    # --- operator / safety controls -----------------------------------------
    def heartbeat(self, t: float) -> None:
        self._last_heartbeat_t = t

    def estop(self) -> None:
        """Latch emergency stop: hard-off the emitter and force ABORT."""
        self._estop = True
        self.laser.emergency_off()
        self.state = FireControlState.ABORT

    def clear_estop(self) -> None:
        self._estop = False
        self.state = FireControlState.IDLE

    def arm(self) -> None:
        self.laser.arm()

    def disarm(self) -> None:
        self.laser.disarm()
        self.state = FireControlState.IDLE

    # --- derived context ------------------------------------------------------
    def _deadman_age(self, t: float) -> float:
        return t - self._last_heartbeat_t

    def _duty_cycle(self, t: float) -> float:
        while self._emissions and (t - self._emissions[0][0]) > self._duty_window_s:
            self._emissions.popleft()
        emitted = sum(d for _, d in self._emissions)
        return emitted / self._duty_window_s if self._duty_window_s > 0 else 1.0

    def _build_context(self, t: float, req: EngagementRequest) -> InterlockContext:
        ctx = dataclasses.replace(req.scene)  # copy scene/system fields
        gs = self.gimbal.state()
        aim_dur = (t - self._aim_start_t) if self._aim_start_t is not None else 0.0
        ctx.laser_armed = self.laser.is_armed()
        ctx.hardware_key_present = self.laser.hardware_key_present()
        ctx.estop_active = self._estop
        ctx.gimbal_settled = gs.settled
        ctx.aim_settled_duration_s = aim_dur
        ctx.beam_on_target = gs.settled and aim_dur >= self.safety.aim_settle_s
        ctx.duty_cycle = self._duty_cycle(t)
        ctx.deadman_age_s = self._deadman_age(t)
        if ctx.range_m is None:
            ctx.range_m = req.range_m
        return ctx

    # --- main tick ------------------------------------------------------------
    def tick(self, t: float, dt: float, req: Optional[EngagementRequest]) -> Optional[FireEvent]:
        """Advance one control step. Returns a FireEvent on fire or abort."""
        if self._estop:
            self.state = FireControlState.ABORT
            return None

        # Cooldown gate.
        if t < self._cooldown_until:
            self.state = FireControlState.COOLDOWN
            self.gimbal.update(dt)
            return None

        if req is None:
            # No candidate: relax to acquire/idle and recenter slowly.
            self.state = FireControlState.ACQUIRE
            self._aim_start_t = None
            self.gimbal.update(dt)
            return None

        # We have a candidate: command the gimbal toward it and slew.
        self.state = FireControlState.TRACK
        prev = self.gimbal.state()
        # Only treat the aim as disturbed if the new command exceeds the gimbal's
        # settle tolerance — otherwise micro-jitter from a moving target would
        # reset the settle timer every frame and we could never fire.
        tol = getattr(getattr(self.gimbal, "cfg", None), "settle_tolerance_deg", 0.5)
        moving = (
            abs(prev.target_pan_deg - req.pan_deg) > tol
            or abs(prev.target_tilt_deg - req.tilt_deg) > tol
        )
        self.gimbal.command(req.pan_deg, req.tilt_deg)
        if moving:
            self._aim_start_t = None
        self.gimbal.update(dt)
        gs = self.gimbal.state()
        if gs.settled and self._aim_start_t is None:
            self._aim_start_t = t  # start counting aim-dwell once settled

        # SAFETY_CHECK: evaluate ALL interlocks against the live context.
        self.state = FireControlState.SAFETY_CHECK
        ctx = self._build_context(t, req)
        result = self.ilm.evaluate(ctx)
        self.last_result = result

        if not result.passed:
            # Distinguish a transient "still aiming" from a real safety abort.
            blocking = [f for f in result.failed if f not in ("gimbal_settled", "beam_on_target")]
            if blocking:
                self.state = FireControlState.ABORT
                # Deduplicate: log a refusal once per (target, reason), not every
                # frame the condition persists. Keeps the forensic log meaningful
                # while still recording every distinct safety refusal.
                key = (req.track_id, result.reason)
                if key == self._last_abort_key:
                    return None
                self._last_abort_key = key
                ev = FireEvent(
                    timestamp=t,
                    track_id=req.track_id,
                    fired=False,
                    reason=result.reason,
                    interlocks=dict(result.checks),
                    pan_deg=gs.pan_deg,
                    tilt_deg=gs.tilt_deg,
                )
                self.audit.record(ev)
                return ev
            # else: just not settled yet — keep aiming, no event.
            self.state = FireControlState.AIM
            return None

        # All interlocks pass -> FIRE.
        self.state = FireControlState.FIRE
        pulse = self.laser.fire(self.laser_cfg.power_w, self.laser_cfg.dwell_ms, t)
        self._emissions.append((t, pulse.dwell_ms / 1000.0))
        self._cooldown_until = t + self.laser_cfg.cooldown_ms / 1000.0
        self._aim_start_t = None
        self._last_abort_key = None
        self.state = FireControlState.CONFIRM
        ev = FireEvent(
            timestamp=t,
            track_id=req.track_id,
            fired=True,
            reason="all_interlocks_passed",
            interlocks=dict(result.checks),
            pan_deg=gs.pan_deg,
            tilt_deg=gs.tilt_deg,
            power_w=pulse.power_w,
            dwell_ms=pulse.dwell_ms,
        )
        self.audit.record(ev)
        return ev

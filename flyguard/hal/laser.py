"""Laser device abstraction.

SAFETY: This module deliberately contains no logic that decides *whether* to
fire — that authority lives exclusively in `flyguard.laser.firecontrol` /
`flyguard.laser.interlocks`. A LaserDevice only emits when explicitly commanded
by the fire-control state machine, which itself fires only after every
independent interlock passes (default-deny).

`SimLaser` is the only adapter that "emits" (it just records the event).
`GatedRealLaser` is intentionally disabled and raises unless a real deployment
has satisfied the legal/eye-safety checklist in docs/SAFETY.md and explicitly
flips the gate — which this shipped code never does.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import List

from ..config import LaserConfig


@dataclass
class LaserPulse:
    timestamp: float
    power_w: float
    dwell_ms: float


class LaserDevice(abc.ABC):
    """Interface for a laser payload. Always default-OFF and disarmed."""

    @abc.abstractmethod
    def is_armed(self) -> bool:
        ...

    @abc.abstractmethod
    def arm(self) -> None:
        """Arm the emitter (still requires a fire command to emit)."""

    @abc.abstractmethod
    def disarm(self) -> None:
        """Disarm: hardware-level inhibit of all emission."""

    @abc.abstractmethod
    def hardware_key_present(self) -> bool:
        """Physical arming key/jumper present? Interlock requirement."""

    @abc.abstractmethod
    def fire(self, power_w: float, dwell_ms: float, t: float) -> LaserPulse:
        """Emit a single bounded pulse. Caller (FireControl) is the only
        authority permitted to call this, and only post-interlock."""

    @abc.abstractmethod
    def emergency_off(self) -> None:
        """Immediate hard kill of emission + disarm."""


class SimLaser(LaserDevice):
    """Simulated laser. Records pulses; never emits real energy."""

    def __init__(self, cfg: LaserConfig):
        self.cfg = cfg
        self._armed = False
        self._key = True  # simulated hardware key always present in sim
        self.pulses: List[LaserPulse] = []
        self.total_emission_s = 0.0

    def is_armed(self) -> bool:
        return self._armed

    def arm(self) -> None:
        self._armed = True

    def disarm(self) -> None:
        self._armed = False

    def hardware_key_present(self) -> bool:
        return self._key

    def fire(self, power_w: float, dwell_ms: float, t: float) -> LaserPulse:
        if not self._armed:
            raise RuntimeError("SimLaser.fire called while disarmed (interlock bug)")
        # Clamp to configured device limits as a last line of defense.
        power_w = min(power_w, self.cfg.power_w)
        dwell_ms = min(dwell_ms, self.cfg.dwell_ms)
        pulse = LaserPulse(timestamp=t, power_w=power_w, dwell_ms=dwell_ms)
        self.pulses.append(pulse)
        self.total_emission_s += dwell_ms / 1000.0
        return pulse

    def emergency_off(self) -> None:
        self._armed = False


class GatedRealLaser(LaserDevice):
    """Real laser adapter — DISABLED BY DESIGN.

    Constructing or firing this raises. A genuine deployment must implement the
    hardware driver here *and* satisfy docs/SAFETY.md + docs/REGULATORY.md
    (FAA Part 107, FDA 21 CFR 1040 / IEC 60825, NOHD analysis, LSO sign-off)
    before flipping the gate. Shipped Flyguard never enables it.
    """

    _GATE_OPEN = False  # never True in shipped code

    def __init__(self, cfg: LaserConfig):
        if not self._GATE_OPEN:
            raise RuntimeError(
                "GatedRealLaser is disabled. Real laser emission requires "
                "completing the safety/regulatory checklist in docs/SAFETY.md "
                "and is intentionally not enabled in shipped Flyguard. Use the "
                "'sim' laser adapter."
            )
        self.cfg = cfg  # pragma: no cover

    def is_armed(self) -> bool:  # pragma: no cover
        return False

    def arm(self) -> None:  # pragma: no cover
        raise RuntimeError("disabled")

    def disarm(self) -> None:  # pragma: no cover
        pass

    def hardware_key_present(self) -> bool:  # pragma: no cover
        return False

    def fire(self, power_w: float, dwell_ms: float, t: float):  # pragma: no cover
        raise RuntimeError("disabled")

    def emergency_off(self) -> None:  # pragma: no cover
        pass


def build_laser(cfg: LaserConfig) -> LaserDevice:
    if cfg.adapter == "sim":
        return SimLaser(cfg)
    if cfg.adapter == "real":
        return GatedRealLaser(cfg)  # raises by design
    raise ValueError(f"Unknown laser adapter: {cfg.adapter}")

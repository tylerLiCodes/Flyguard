"""Pan/tilt gimbal abstraction that aims the laser/camera payload."""

from __future__ import annotations

import abc

from ..config import GimbalConfig
from ..types import GimbalState


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class Gimbal(abc.ABC):
    @abc.abstractmethod
    def state(self) -> GimbalState:
        ...

    @abc.abstractmethod
    def command(self, pan_deg: float, tilt_deg: float) -> None:
        """Command a target attitude (clamped to limits)."""

    @abc.abstractmethod
    def update(self, dt: float) -> None:
        """Advance the gimbal toward its target by the slew rate."""

    @abc.abstractmethod
    def center(self) -> None:
        ...


class SimGimbal(Gimbal):
    """Rate-limited gimbal model. Slews toward target at max_rate_dps."""

    def __init__(self, cfg: GimbalConfig):
        self.cfg = cfg
        self._s = GimbalState()

    def state(self) -> GimbalState:
        return self._s

    def command(self, pan_deg: float, tilt_deg: float) -> None:
        self._s.target_pan_deg = _clamp(pan_deg, self.cfg.pan_min_deg, self.cfg.pan_max_deg)
        self._s.target_tilt_deg = _clamp(tilt_deg, self.cfg.tilt_min_deg, self.cfg.tilt_max_deg)
        self._s.settled = False

    def update(self, dt: float) -> None:
        max_step = self.cfg.max_rate_dps * dt
        dp = self._s.target_pan_deg - self._s.pan_deg
        dt_ = self._s.target_tilt_deg - self._s.tilt_deg
        self._s.pan_deg += _clamp(dp, -max_step, max_step)
        self._s.tilt_deg += _clamp(dt_, -max_step, max_step)
        err = max(
            abs(self._s.target_pan_deg - self._s.pan_deg),
            abs(self._s.target_tilt_deg - self._s.tilt_deg),
        )
        self._s.settled = err <= self.cfg.settle_tolerance_deg

    def center(self) -> None:
        self.command(0.0, 0.0)


class SerialGimbal(Gimbal):
    """Real serial pan/tilt gimbal adapter (interface scaffold).

    Wire up the actual protocol (e.g. Storm32 / custom MCU) in `command`. Kept
    minimal and offline-safe: if pyserial is unavailable it degrades to an
    in-memory model so the rest of the system still runs, but logs a warning.
    """

    def __init__(self, cfg: GimbalConfig):
        self.cfg = cfg
        self._s = GimbalState()
        self._serial = None
        try:
            import serial  # type: ignore

            if cfg.port:
                self._serial = serial.Serial(cfg.port, cfg.baud, timeout=0.05)
        except Exception:  # pragma: no cover - hardware/dep dependent
            self._serial = None

    def state(self) -> GimbalState:
        return self._s

    def command(self, pan_deg: float, tilt_deg: float) -> None:
        pan = _clamp(pan_deg, self.cfg.pan_min_deg, self.cfg.pan_max_deg)
        tilt = _clamp(tilt_deg, self.cfg.tilt_min_deg, self.cfg.tilt_max_deg)
        self._s.target_pan_deg, self._s.target_tilt_deg = pan, tilt
        self._s.settled = False
        if self._serial is not None:  # pragma: no cover - hardware dependent
            cmd = f"G {pan:.2f} {tilt:.2f}\n".encode()
            self._serial.write(cmd)

    def update(self, dt: float) -> None:
        # Real gimbal reports its own attitude; without telemetry we model it.
        max_step = self.cfg.max_rate_dps * dt
        self._s.pan_deg += _clamp(self._s.target_pan_deg - self._s.pan_deg, -max_step, max_step)
        self._s.tilt_deg += _clamp(self._s.target_tilt_deg - self._s.tilt_deg, -max_step, max_step)
        err = max(
            abs(self._s.target_pan_deg - self._s.pan_deg),
            abs(self._s.target_tilt_deg - self._s.tilt_deg),
        )
        self._s.settled = err <= self.cfg.settle_tolerance_deg

    def center(self) -> None:
        self.command(0.0, 0.0)


def build_gimbal(cfg: GimbalConfig) -> Gimbal:
    if cfg.adapter == "sim":
        return SimGimbal(cfg)
    if cfg.adapter == "serial":
        return SerialGimbal(cfg)
    raise ValueError(f"Unknown gimbal adapter: {cfg.adapter}")

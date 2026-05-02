"""Best-effort PX4 SITL + Gazebo launcher.

Flyguard's default sim path is the dependency-free :class:`SimFlight` model, so
PX4/Gazebo are NOT required. When you DO have a PX4 firmware checkout and want
full physics + a real MAVLink endpoint (set ``flight.adapter: mavsdk``), this
helper launches ``make px4_sitl gz_x500`` and waits for the MAVLink UDP port.

It shells out to the PX4 toolchain, which must be installed separately; see
docs/HARDWARE.md. If PX4 isn't found it raises with guidance.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Optional


class PX4SITL:
    def __init__(self, px4_dir: Optional[str] = None, target: str = "gz_x500"):
        self.px4_dir = px4_dir or os.environ.get("PX4_DIR")
        self.target = target
        self.proc: Optional[subprocess.Popen] = None

    def available(self) -> bool:
        return bool(self.px4_dir and os.path.isdir(self.px4_dir) and shutil.which("make"))

    def start(self) -> None:
        if not self.available():
            raise RuntimeError(
                "PX4 SITL not available. Set PX4_DIR to a PX4-Autopilot checkout "
                "(see docs/HARDWARE.md), or use flight.adapter='sim' (default), which "
                "needs no external simulator."
            )
        self.proc = subprocess.Popen(
            ["make", f"px4_sitl", self.target],
            cwd=self.px4_dir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def wait_ready(self, timeout: float = 60.0) -> bool:
        """Wait until the SITL MAVLink offboard UDP port (14540) is reachable."""
        import socket

        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.settimeout(1.0)
                s.sendto(b"\x00", ("127.0.0.1", 14540))
                s.close()
                return True
            except OSError:  # pragma: no cover
                time.sleep(1.0)
        return False  # pragma: no cover

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self.proc.kill()
            self.proc = None

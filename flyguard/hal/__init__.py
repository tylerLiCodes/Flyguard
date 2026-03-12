"""Hardware Abstraction Layer.

Every physical device is reached through an interface so simulation and real
hardware share one code path. Factories pick the concrete adapter from config.
"""

from .camera import CameraSource, build_camera
from .flight import FlightController, build_flight_controller
from .gimbal import Gimbal, build_gimbal
from .laser import LaserDevice, build_laser

__all__ = [
    "CameraSource",
    "build_camera",
    "FlightController",
    "build_flight_controller",
    "Gimbal",
    "build_gimbal",
    "LaserDevice",
    "build_laser",
]

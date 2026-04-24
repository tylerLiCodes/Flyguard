"""Async engine: wires perception, targeting, fire-control, and flight together.

One :meth:`Engine.tick` is a full control cycle:

  1. advance flight model + refresh telemetry
  2. drive the patrol runner (failsafes preempt)
  3. read a camera frame -> detect -> track
  4. pick a candidate horn-fly target, solve aim angles + range
  5. build the SCENE/SYSTEM portion of the interlock context
  6. hand it to FireControl, which adds actuator/timing fields, evaluates ALL
     interlocks, and fires only if every one passes
  7. on a (sim) fire, tell the scene to remove the targeted fly; log the event
  8. publish an :class:`EngineSnapshot` for the GCS

Uses a virtual clock so simulation is deterministic and can run faster than
real time; pass ``realtime=True`` to pace to wall-clock for the live dashboard.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..config import FlyguardConfig
from ..flight import Geofence, PatrolRunner, PatrolStatus, generate_patrol
from ..hal import build_camera, build_flight_controller, build_gimbal, build_laser
from ..laser import FireControl, InterlockContext, InterlockManager
from ..laser.audit import AuditLog
from ..laser.firecontrol import EngagementRequest, FireControlState
from ..perception import ByteTrackLite, ProtectedMask, TargetingSolver, build_detector
from ..types import FireEvent, Telemetry, Track
from .statemachine import SystemState, SystemStateMachine


@dataclass
class EngineSnapshot:
    t: float = 0.0
    state: str = "INIT"
    fire_state: str = "IDLE"
    telemetry: Optional[Telemetry] = None
    patrol_status: str = "IDLE"
    patrol_index: int = 0
    patrol_total: int = 0
    interlocks: dict = field(default_factory=dict)
    tracks: List[dict] = field(default_factory=list)
    target_track_id: Optional[int] = None
    kills: int = 0
    alive_flies: Optional[int] = None
    aborts: int = 0
    armed: bool = False
    estop: bool = False
    failsafe: Optional[str] = None


class Engine:
    def __init__(
        self,
        cfg: FlyguardConfig,
        scene=None,
        audit_path: Optional[str] = None,
        seed: int = 0,
        dt: float = 0.05,
        realtime: bool = False,
    ):
        self.cfg = cfg
        self.dt = dt
        self.realtime = realtime
        self.t = 0.0

        self.geofence = Geofence(cfg.geofence)
        home = self.geofence.centroid()

        # HAL
        self.flight = build_flight_controller(cfg.flight, home, cruise_speed=cfg.patrol.cruise_speed_mps)
        self.camera = build_camera(cfg.camera, seed=seed)
        self.gimbal = build_gimbal(cfg.gimbal)
        self.laser = build_laser(cfg.laser)

        # Wire the sim scene into the sim camera if provided.
        self.scene = scene
        if scene is not None and hasattr(self.camera, "scene"):
            self.camera.scene = scene

        # Perception
        self.detector = build_detector(cfg.detector)
        self.tracker = ByteTrackLite(iou_threshold=0.1, min_hits=1, max_age=10)
        self.protected = ProtectedMask(cfg.safety)
        fx, fy, cx, cy = cfg.intrinsics()
        self.targeting = TargetingSolver(fx, fy, cx, cy)

        # Laser fire-control
        self.audit = AuditLog(audit_path)
        self.ilm = InterlockManager(cfg.safety, cfg.laser)
        self.fc = FireControl(self.ilm, self.laser, self.gimbal, cfg.safety, cfg.laser, audit=self.audit)

        # Flight plan
        self.plan = generate_patrol(cfg.geofence, cfg.patrol)
        self.patrol = PatrolRunner(self.plan, self.geofence, cfg.flight)

        # Orchestration
        self.sm = SystemStateMachine()
        self.armed = False
        self._estop = False
        self.kill_log: List[FireEvent] = []
        self.snapshot = EngineSnapshot()
        self.last_frame = None       # latest camera Frame (for GCS video feed)
        self._stop = False

    # --- operator controls ----------------------------------------------------
    def arm(self) -> None:
        self.armed = True

    def request_disarm(self) -> None:
        self.armed = False
        if self.sm.state in (SystemState.PATROL, SystemState.ENGAGE, SystemState.ARM):
            self.sm.to(SystemState.RTL)

    def estop(self) -> None:
        self._estop = True
        self.fc.estop()
        if self.sm.state != SystemState.ESTOP:
            self.sm.estop()

    def clear_estop(self) -> None:
        self._estop = False
        self.fc.clear_estop()

    def stop(self) -> None:
        self._stop = True

    # --- lifecycle ------------------------------------------------------------
    async def start(self) -> None:
        await self.flight.connect()

    # --- target selection -----------------------------------------------------
    def _select_candidate(self, tracks: List[Track]) -> Optional[Track]:
        flies = [t for t in tracks if t.label == "horn_fly"]
        if not flies:
            return None
        cx = self.cfg.camera.width / 2.0
        cy = self.cfg.camera.height / 2.0
        return min(flies, key=lambda t: (t.bbox.cx - cx) ** 2 + (t.bbox.cy - cy) ** 2)

    def _build_engagement(
        self, tracks: List[Track], tel: Telemetry
    ) -> Tuple[Optional[EngagementRequest], Optional[Track]]:
        candidate = self._select_candidate(tracks)
        if candidate is None:
            return None, None
        pan, tilt = self.targeting.solve(candidate)
        rng = self.targeting.estimate_range(candidate, tel.altitude_m)
        clear_protected, clear_eye, _reason = self.protected.is_target_safe(candidate, tracks)
        scene_ctx = InterlockContext(
            system_armed=self.armed and self.sm.state in (SystemState.PATROL, SystemState.ENGAGE),
            estop_active=self._estop,
            within_geofence=self.geofence.within(tel.lat, tel.lon, tel.altitude_m),
            protected_in_frame=self.protected.person_present(tracks),
            target_label=candidate.label,
            target_confidence=candidate.confidence,
            target_clear_of_protected=clear_protected,
            target_clear_of_cattle_eye=clear_eye,
            range_m=rng,
        )
        req = EngagementRequest(
            track_id=candidate.track_id,
            pan_deg=pan,
            tilt_deg=tilt,
            scene=scene_ctx,
            range_m=rng,
        )
        return req, candidate

    # --- one control cycle ----------------------------------------------------
    async def tick(self) -> None:
        dt = self.dt
        self.t += dt
        self.fc.heartbeat(self.t)  # operator dead-man; GCS refreshes this in real ops

        await self.flight.update(dt)
        tel = self.flight.telemetry()
        state = self.sm.state

        # --- state progression ---
        if state == SystemState.ESTOP:
            self._publish(tel, [], None, None)
            return

        if state == SystemState.INIT:
            if self.armed:
                await self.flight.arm()
                await self.flight.takeoff(self.cfg.flight.takeoff_altitude_m)
                self.fc.arm()
                self.sm.to(SystemState.ARM)

        elif state == SystemState.ARM:
            if tel.in_air and tel.altitude_m >= 0.9 * self.cfg.flight.takeoff_altitude_m:
                self.sm.to(SystemState.PATROL)

        elif state in (SystemState.PATROL, SystemState.ENGAGE):
            pstatus = await self.patrol.step(self.flight, dt, self.cfg.patrol.scan_dwell_s)
            if pstatus == PatrolStatus.FAILSAFE:
                self.fc.disarm()
                self.sm.to(SystemState.RTL)
            else:
                await self._run_engagement(tel)
                # Auto-RTL once the pasture is clear (sim convenience).
                if self.scene is not None and self.scene.alive_flies() == 0:
                    self.fc.disarm()
                    self.sm.to(SystemState.RTL)

        elif state == SystemState.RTL:
            if not tel.in_air:
                self.sm.to(SystemState.LAND)

        elif state == SystemState.LAND:
            await self.flight.land()
            if not tel.in_air:
                self.sm.to(SystemState.DISARM)

        elif state == SystemState.DISARM:
            await self.flight.disarm()
            self.fc.disarm()
            self.sm.to(SystemState.DONE)

        elif state == SystemState.DONE:
            self._stop = True

        # Publish (engagement path publishes its own richer snapshot).
        if self.sm.state not in (SystemState.PATROL, SystemState.ENGAGE):
            self._publish(tel, [], None, None)

    async def _run_engagement(self, tel: Telemetry) -> None:
        frame = self.camera.read()
        self.last_frame = frame
        tracks: List[Track] = []
        req = None
        candidate = None
        if frame is not None:
            dets = self.detector.detect(frame)
            tracks = self.tracker.update(dets)
            req, candidate = self._build_engagement(tracks, tel)

        # Toggle PATROL <-> ENGAGE based on candidate presence.
        if candidate is not None and self.sm.state == SystemState.PATROL:
            self.sm.to(SystemState.ENGAGE)
        elif candidate is None and self.sm.state == SystemState.ENGAGE:
            self.sm.to(SystemState.PATROL)

        ev = self.fc.tick(self.t, self.dt, req)
        if ev is not None:
            if ev.fired:
                self.kill_log.append(ev)
                if self.scene is not None and candidate is not None:
                    self.scene.kill_fly_at(candidate.bbox.cx, candidate.bbox.cy)
            elif not ev.fired:
                self.kill_log.append(ev)  # aborts are logged too (for GCS)

        self._publish(tel, tracks, req, candidate)

    def _publish(self, tel, tracks, req, candidate) -> None:
        self.snapshot = EngineSnapshot(
            t=round(self.t, 3),
            state=self.sm.state.value,
            fire_state=self.fc.state.value,
            telemetry=tel,
            patrol_status=self.patrol.status.value,
            patrol_index=self.patrol.index,
            patrol_total=len(self.plan),
            interlocks=dict(self.fc.last_result.checks) if self.fc.last_result else {},
            tracks=[
                {
                    "id": t.track_id,
                    "label": t.label,
                    "conf": round(t.confidence, 2),
                    "bbox": [round(t.bbox.x1, 1), round(t.bbox.y1, 1), round(t.bbox.x2, 1), round(t.bbox.y2, 1)],
                }
                for t in tracks
            ],
            target_track_id=candidate.track_id if candidate else None,
            kills=self.audit.fire_count(),
            alive_flies=self.scene.alive_flies() if self.scene is not None else None,
            aborts=self.audit.abort_count(),
            armed=self.armed,
            estop=self._estop,
            failsafe=self.patrol.failsafe_reason,
        )

    # --- run loop -------------------------------------------------------------
    async def run(self, max_ticks: Optional[int] = None, auto_arm: bool = True) -> EngineSnapshot:
        await self.start()
        if auto_arm:
            self.arm()
        n = 0
        while not self._stop:
            await self.tick()
            n += 1
            if max_ticks is not None and n >= max_ticks:
                break
            if self.sm.state == SystemState.DONE:
                break
            if self.realtime:
                await asyncio.sleep(self.dt)
        return self.snapshot

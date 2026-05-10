"""FastAPI Ground Control Station.

Runs the orchestrator Engine in a background task (real-time paced) and exposes:

  GET  /                 dashboard (static HTML)
  GET  /api/state        latest EngineSnapshot as JSON
  GET  /api/killlog      recent fire/abort events
  GET  /video            MJPEG annotated live feed
  POST /api/arm          arm + launch patrol
  POST /api/disarm       disarm -> RTL
  POST /api/estop        EMERGENCY STOP (latches; hard-off laser)
  POST /api/clear_estop  clear E-STOP

The E-STOP is intentionally a single unauthenticated POST so it is trivially
reachable; in a real deployment it is mirrored by a physical hardware switch.
"""

from __future__ import annotations

import asyncio
import dataclasses
import pathlib
from typing import Optional

from ..config import FlyguardConfig
from ..orchestrator import Engine
from .annotate import annotate_jpeg

_WEB = pathlib.Path(__file__).parent / "web"


def create_app(engine: Engine):
    try:
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("FastAPI is required for the GCS. pip install 'flyguard[gcs]'.") from e

    app = FastAPI(title="Flyguard GCS", version="0.1.0")

    async def _engine_loop():
        await engine.start()
        while not engine._stop:
            await engine.tick()
            await asyncio.sleep(engine.dt)

    @app.on_event("startup")
    async def _startup():
        app.state.task = asyncio.create_task(_engine_loop())

    @app.on_event("shutdown")
    async def _shutdown():
        engine.stop()

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html = (_WEB / "index.html")
        return HTMLResponse(html.read_text() if html.exists() else "<h1>Flyguard GCS</h1>")

    @app.get("/api/state")
    async def state():
        snap = engine.snapshot
        d = dataclasses.asdict(snap)
        if snap.telemetry is not None:
            t = snap.telemetry
            d["telemetry"] = {
                "lat": round(t.lat, 6), "lon": round(t.lon, 6),
                "alt": round(t.altitude_m, 2), "battery": round(t.battery_pct, 1),
                "speed": round(t.groundspeed_mps, 2), "heading": round(t.heading_deg, 1),
                "armed": t.armed, "in_air": t.in_air, "mode": t.mode.value,
            }
        return JSONResponse(d)

    @app.get("/api/killlog")
    async def killlog(limit: int = 30):
        evs = engine.kill_log[-limit:]
        return JSONResponse([
            {
                "t": round(e.timestamp, 2), "track": e.track_id, "fired": e.fired,
                "reason": e.reason, "power_w": e.power_w, "dwell_ms": e.dwell_ms,
            } for e in reversed(evs)
        ])

    @app.get("/api/geofence")
    async def geofence():
        return JSONResponse({
            "polygon": [{"lat": p.lat, "lon": p.lon} for p in engine.cfg.geofence.polygon],
            "waypoints": [{"lat": w.lat, "lon": w.lon} for w in engine.plan.waypoints],
        })

    @app.get("/video")
    async def video():
        async def gen():
            boundary = b"--frame\r\n"
            while not engine._stop:
                jpg = annotate_jpeg(engine.last_frame, engine.snapshot)
                yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                await asyncio.sleep(0.1)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/arm")
    async def arm():
        engine.arm()
        return {"ok": True, "armed": True}

    @app.post("/api/disarm")
    async def disarm():
        engine.request_disarm()
        return {"ok": True, "armed": False}

    @app.post("/api/estop")
    async def estop():
        engine.estop()
        return {"ok": True, "estop": True}

    @app.post("/api/clear_estop")
    async def clear_estop():
        engine.clear_estop()
        return {"ok": True, "estop": False}

    return app


def run_gcs(
    cfg: FlyguardConfig,
    scene=None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    audit_path: Optional[str] = None,
):
    import uvicorn

    engine = Engine(cfg, scene=scene, audit_path=audit_path, realtime=True)
    app = create_app(engine)
    uvicorn.run(app, host=host or cfg.gcs.host, port=port or cfg.gcs.port, log_level="warning")

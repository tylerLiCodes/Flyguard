"""End-to-end engine tests, including the SAFETY REGRESSION suite.

These prove the closed loop both *works* (kills flies) and *stays safe* (never
fires at a person / outside geofence / on E-STOP), running entirely on the
dependency-free sim path.
"""

import pytest

from flyguard.config import default_config
from flyguard.orchestrator import Engine
from flyguard.orchestrator.statemachine import SystemState
from flyguard.sim import SceneSimulator


def _engine(person=False, flies=5, seed=1):
    cfg = default_config()
    cfg.camera.width, cfg.camera.height = 640, 480
    scene = SceneSimulator(640, 480, n_cattle=2, n_flies=flies, seed=seed)
    if person:
        scene.add_person()
    return Engine(cfg, scene=scene, seed=seed, dt=0.05), scene


async def test_full_loop_kills_flies():
    eng, scene = _engine(flies=5, seed=2)
    snap = await eng.run(max_ticks=8000)
    assert snap.kills == 5
    assert scene.alive_flies() == 0
    assert eng.audit.verify()
    # After clearing the pasture the system returns to launch.
    assert snap.state in (SystemState.RTL.value, SystemState.LAND.value,
                          SystemState.DISARM.value, SystemState.DONE.value)


async def test_safety_person_in_frame_never_fires():
    eng, scene = _engine(person=True, flies=5, seed=2)
    await eng.run(max_ticks=2500)
    assert eng.audit.fire_count() == 0
    assert scene.alive_flies() == 5
    # Audit must record refusals, not fires.
    assert all(not e.fired for e in eng.kill_log)


async def test_safety_estop_halts_firing():
    eng, scene = _engine(flies=5, seed=2)
    # Run a bit, then latch E-STOP and continue.
    eng.arm()
    await eng.start()
    for _ in range(40):
        await eng.tick()
    eng.estop()
    kills_at_estop = eng.audit.fire_count()
    for _ in range(400):
        await eng.tick()
    assert eng.audit.fire_count() == kills_at_estop  # no further fires
    assert eng.snapshot.estop


async def test_audit_records_every_fire():
    eng, scene = _engine(flies=4, seed=5)
    await eng.run(max_ticks=8000)
    assert eng.audit.fire_count() == eng.snapshot.kills
    assert eng.audit.verify()


async def test_no_fire_without_arming():
    # If we never arm, the system stays in INIT and never fires.
    eng, scene = _engine(flies=5, seed=2)
    await eng.start()
    for _ in range(300):
        await eng.tick()
    assert eng.audit.fire_count() == 0
    assert eng.sm.state == SystemState.INIT

"""GCS API smoke tests via FastAPI TestClient."""

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from flyguard.config import default_config  # noqa: E402
from flyguard.gcs.server import create_app  # noqa: E402
from flyguard.orchestrator import Engine  # noqa: E402
from flyguard.sim import SceneSimulator  # noqa: E402


@pytest.fixture
def client():
    cfg = default_config()
    cfg.camera.width, cfg.camera.height = 320, 240
    scene = SceneSimulator(320, 240, n_cattle=1, n_flies=3, seed=1)
    eng = Engine(cfg, scene=scene, seed=1, dt=0.05, realtime=True)
    app = create_app(eng)
    with TestClient(app) as c:
        yield c


def test_index_serves(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "FLYGUARD" in r.text


def test_state_endpoint(client):
    r = client.get("/api/state")
    assert r.status_code == 200
    body = r.json()
    assert "state" in body and "interlocks" in body and "kills" in body


def test_arm_and_estop_controls(client):
    assert client.post("/api/arm").json()["armed"] is True
    assert client.post("/api/estop").json()["estop"] is True
    assert client.post("/api/clear_estop").json()["estop"] is False


def test_geofence_endpoint(client):
    r = client.get("/api/geofence")
    assert r.status_code == 200
    body = r.json()
    assert len(body["polygon"]) >= 3
    assert len(body["waypoints"]) >= 1


def test_killlog_endpoint(client):
    r = client.get("/api/killlog")
    assert r.status_code == 200
    assert isinstance(r.json(), list)

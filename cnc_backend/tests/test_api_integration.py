"""Phase 6/7: the backend app with continuous learning mounted.

Checks that existing monitoring endpoints still work, the worker hook feeds
the collector without disturbing processing, and the review -> dataset ->
approval -> deployment -> rollback path works over HTTP with real model
verification.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

import config
from conftest import person, textured_frame
from continuous_learning.dataset_manager import COCO_NAMES

ADMIN = {"X-Admin-User": "admin"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "learning_dir", tmp_path / "learning")
    monkeypatch.setattr(config, "learning_models_dir", tmp_path / "models")
    monkeypatch.setattr(config, "routine_sample_interval", 0.0)
    from monitoring import api
    with TestClient(api.app) as c:
        c.api = api
        yield c
    api.learning.__dict__.update(collector=None, deployments=None, trainer=None)


def test_existing_monitoring_endpoints_still_work(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/events").status_code == 200
    assert client.get("/detection/camera_99/status").status_code in (200, 404)


def test_worker_feeds_collector_without_blocking(client, tmp_path):
    from camera.worker import CameraWorker
    from events.event_manager import EventManager
    from safety.rules import SafetyRules
    from zones.zone_manager import ZoneManager
    learning = client.api.learning

    class FakePose:
        def detect(self, frame, tracker, augment=False):
            return []

        @staticmethod
        def head_down_from_keypoints(*a):
            return None

    worker = CameraWorker("camera_test", "none", config, "cpu", False, None, FakePose(),
                          EventManager(tmp_path / "out"), ZoneManager(tmp_path / "out", 60),
                          collector=learning.collector)
    worker.zones = [np.array([[0, 0], [640, 0], [640, 360], [0, 360]])]
    worker.safety = SafetyRules("camera_test", 1, worker.event_manager, config)
    worker._process_one(textured_frame(1), 0, 0.0)
    assert worker.running and worker.error is None
    learning.collector.drain()
    overview = client.get("/learning/overview").json()
    assert overview["collection"]["total"] == 1
    assert overview["collection"]["per_camera"][0]["camera_id"] == "camera_test"


def test_review_requires_a_name_and_audits(client):
    learning = client.api.learning
    learning.collector.observe("cam1", textured_frame(2), [person()])
    learning.collector.drain()
    image = client.get("/learning/images", params={"status": "pending"}).json()["items"][0]
    assert client.get(f"/learning/images/{image['id']}/file").headers["content-type"] == "image/jpeg"
    # Decisions without an administrator name are refused.
    assert client.post(f"/learning/images/{image['id']}/approve", json={}).status_code == 400
    detail = client.get(f"/learning/images/{image['id']}").json()
    anns = [{"task": a["task"], "box": [a["x1"], a["y1"], a["x2"], a["y2"]], "keypoints": a["keypoints"],
             "source": a["source"]} for a in detail["annotations"]]
    anns.append({"task": "phone", "box": [130, 120, 150, 150], "source": "human"})
    saved = client.put(f"/learning/images/{image['id']}/annotations", json={"annotations": anns}, headers=ADMIN)
    assert saved.status_code == 200 and len(saved.json()["annotations"]) == 3
    approved = client.post(f"/learning/images/{image['id']}/approve", json={"note": "ok"}, headers=ADMIN)
    assert approved.json()["status"] == "approved"
    assert client.put(f"/learning/images/{image['id']}/annotations", json={"annotations": []},
                      headers=ADMIN).status_code == 400
    audit = client.get("/learning/audit").json()
    assert any(e["action"] == "image.approve" and e["actor"] == "admin" for e in audit)


def test_decisions_need_a_name_but_no_login(client):
    """No authentication: reads are open, decisions only need a name for the audit log."""
    assert client.get("/learning/overview").status_code == 200
    r = client.post("/learning/retention/run")
    assert r.status_code == 400 and "name" in r.json()["detail"]
    assert client.post("/learning/retention/run", headers=ADMIN).status_code == 200


def test_camera_controls_and_hardware(client):
    r = client.post("/learning/cameras/cam5", json={"collection_enabled": False}, headers=ADMIN)
    assert r.json()["collection_enabled"] == 0
    hw = client.get("/learning/hardware").json()
    assert hw["training_device"] in ("0", "cpu")


def test_deploy_and_rollback_over_http_with_real_verification(client, tmp_path):
    from ultralytics import YOLO
    learning = client.api.learning
    weights = tmp_path / "candidate.pt"
    model = YOLO("yolo11n.yaml")
    model.model.names = dict(enumerate(COCO_NAMES))
    model.save(str(weights))
    cand = learning.registry.register_candidate("phone", weights, notes="test")
    learning.registry.set_validation(cand["id"], {"passed": True, "checks": []}, True)
    # Deploy without approval is refused.
    assert client.post(f"/learning/models/{cand['id']}/deploy", json={}, headers=ADMIN).status_code == 400
    assert client.post(f"/learning/models/{cand['id']}/approve", json={}).status_code == 400
    assert client.post(f"/learning/models/{cand['id']}/approve", json={"reason": "better"},
                       headers=ADMIN).json()["status"] == "approved"
    r = client.post(f"/learning/models/{cand['id']}/deploy", json={}, headers=ADMIN)
    assert r.status_code == 200, r.text
    assert r.json()["deployed"]["status"] == "production"
    assert r.json()["live_reload"] == {}  # no cameras running in the test
    assert client.api.live_model_path("phone", "/env/x.pt").endswith("production/phone.pt")
    models = client.get("/learning/models").json()
    assert models["production"]["phone"]["id"] == cand["id"]
    back = client.post("/learning/models/rollback/phone", json={}, headers=ADMIN)
    assert back.status_code == 200, back.text
    assert back.json()["restored"]["version"] == 0
    assert client.api.live_model_path("phone", "/env/x.pt") == "/env/x.pt"


def test_deploy_rejects_wrong_model_type(client, tmp_path):
    from ultralytics import YOLO
    learning = client.api.learning
    weights = tmp_path / "pose_as_phone.pt"
    model = YOLO("yolo11n-pose.yaml")
    model.model.names = {0: "person"}
    model.save(str(weights))
    cand = learning.registry.register_candidate("phone", weights)
    learning.registry.set_validation(cand["id"], {"passed": True}, True)
    learning.registry.approve(cand["id"], "admin")
    r = client.post(f"/learning/models/{cand['id']}/deploy", json={}, headers=ADMIN)
    assert r.status_code == 400 and "detect model" in r.json()["detail"]
    assert learning.registry.production("phone")["version"] == 0

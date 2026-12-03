"""The real backend app (monitoring.api) exposes /ws and feeds it from real workers.

torch/ultralytics are replaced by light stand-ins when they are not installed,
so this runs on any machine without a GPU or models. Camera workers are fakes
registered in the real ``workers`` dict.
"""
import sys
import threading
import types

import pytest
from fastapi.testclient import TestClient


def _stub(name, **attrs):
    try:
        __import__(name)
        return
    except ImportError:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module


_stub("torch", cuda=types.SimpleNamespace(is_available=lambda: False))
_stub("ultralytics", YOLO=object)

from test_realtime import FakeWorker  # noqa: E402


def read_until(ws, wanted, limit=20):
    """Receive messages until every type in ``wanted`` has been seen (a worker added after
    startup is announced first, which is correct and independent of what we assert)."""
    wanted, seen = set(wanted), []
    for _ in range(limit):
        message = ws.receive_json()
        seen.append(message)
        wanted.discard(message["type"])
        if not wanted:
            return seen
    raise AssertionError(f"never saw {wanted}; got {[m['type'] for m in seen]}")


@pytest.fixture
def api(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "outputs_dir", tmp_path / "outputs", raising=False)
    import monitoring.api as api_module
    api_module.workers.clear()
    # never write test events into the real data/outputs folder
    (tmp_path / "cameras").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(api_module.events, "base", tmp_path / "cameras")
    # keep the test hermetic: no real continuous-learning services
    monkeypatch.setattr("continuous_learning.services.build_services",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disabled in test")))
    api_module.status_monitor.interval = 0.05
    with TestClient(api_module.app) as client:
        yield api_module, client
    api_module.workers.clear()


def test_ws_route_is_registered_and_sends_snapshot_with_live_workers(api):
    api_module, client = api
    api_module.workers["camera_01"] = FakeWorker("camera_01", counts=(1,), allowed=(2,))
    with client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
    assert snap["type"] == "snapshot"
    assert snap["data"]["cameras"]["camera_01"]["person"]["people_inside"] == 1


def test_worker_changes_reach_the_websocket_without_any_polling_by_the_client(api):
    api_module, client = api
    worker = FakeWorker("camera_02", counts=(0,), allowed=(1,))
    api_module.workers["camera_02"] = worker
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        read_until(ws, {"person_detection"})   # baseline: worker announced
        worker.safety.current_zone_counts = [3]
        message = read_until(ws, {"person_detection"})[-1]
        assert message["machine_id"] == 2 and message["data"]["people_inside"] == 3
        worker.reader.connected = False        # camera cable pulled
        assert read_until(ws, {"camera_status"})[-1]["data"]["connected"] is False
        worker.reader.connected = True
        assert read_until(ws, {"camera_status"})[-1]["data"]["connected"] is True
        worker.running = False                 # machine goes offline
        read_until(ws, {"machine_status", "monitoring_status"})


def test_event_log_reaches_websocket_from_inference_thread(api):
    api_module, client = api
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        # EventManager.log is what SafetyRules calls on the inference thread.
        thread = threading.Thread(target=lambda: api_module.events.log(
            "camera_04", 3.0, "HEAD_DOWN_PHONE_VIOLATION", 2, "phone use"))
        thread.start()
        thread.join()
        first = ws.receive_json()
        second = ws.receive_json()
    assert (first["type"], second["type"]) == ("detection_event", "phone_detection")
    assert first["machine_id"] == 4 and first["data"]["details"] == "phone use"


def test_rest_endpoints_still_work(api):
    api_module, client = api
    assert client.get("/health").json() == {"status": "ok"}
    api_module.workers["camera_01"] = FakeWorker("camera_01", counts=(1,), allowed=(1,))
    status = client.get("/detection/camera_01/status").json()
    assert status["running"] is True and status["people_inside"] == 1
    assert client.get("/events").status_code == 200
    stopped = client.post("/detection/camera_01/stop").json()
    assert stopped == {"camera_id": "camera_01", "running": False}


def test_stop_via_rest_is_pushed_immediately(api):
    api_module, client = api
    api_module.status_monitor.interval = 30   # only the poke() after the REST call can wake it
    api_module.workers["camera_01"] = FakeWorker("camera_01")
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        api_module.status_monitor.poke()
        read_until(ws, {"monitoring_status"})  # worker announced as started
        client.post("/detection/camera_01/stop")
        stopped = read_until(ws, {"machine_status", "monitoring_status"})
    assert [m for m in stopped if m["type"] == "monitoring_status"][-1]["data"]["state"] == "stopped"

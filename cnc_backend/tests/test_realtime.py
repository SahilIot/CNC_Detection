"""Real-time WebSocket status push: hub, change detection, event hook.

No GPU, camera or models are needed: workers are replaced by small fakes that
expose the same attributes the monitor reads.
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from events.event_manager import EventManager
from realtime import RealtimeHub, StatusMonitor, create_realtime_router, machine_id_from_camera
from realtime import hub as hub_module


# ------------------------------------------------------------------ fakes
class FakeSafety:
    def __init__(self, counts=(0,), allowed=(1,)):
        self.current_zone_counts = list(counts)
        self.allowed_people_per_zone = list(allowed)
        self.active = {}

    def violation_status(self, zone):
        return {"active": bool(self.active.get(zone)), "started_at": None, "started_display": None}


class FakeReader:
    def __init__(self):
        self.connected = True
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()


class FakeWorker:
    def __init__(self, camera_id="camera_01", counts=(0,), allowed=(1,)):
        self.camera_id = camera_id
        self.running = True
        self.alive = True
        self.error = None
        self.reader = FakeReader()
        self.safety = FakeSafety(counts, allowed)
        self.latest_persons = []
        self.state_lock = threading.Lock()

    def is_alive(self):
        return self.alive


class RecordingHub:
    """Stands in for RealtimeHub: records what the monitor publishes."""
    client_count = 1

    def __init__(self):
        self.messages = []

    def publish(self, type_, data=None, camera_id=None, machine_id=None):
        self.messages.append((type_, data, camera_id))

    def types(self):
        return [m[0] for m in self.messages]

    def clear(self):
        self.messages.clear()


def make_monitor(workers, learning=None):
    hub = RecordingHub()
    monitor = StatusMonitor(hub, lambda: list(workers), lambda: learning)
    return monitor, hub


# ------------------------------------------------------------------ hub over a real WebSocket
@pytest.fixture
def hub_app():
    hub = RealtimeHub(snapshot_provider=lambda: {"cameras": {"camera_01": {"machine": {"running": True}}}})
    app = FastAPI()
    app.include_router(create_realtime_router(hub))

    @app.on_event("startup")
    async def bind():
        hub.bind_loop(asyncio.get_running_loop())

    with TestClient(app) as client:
        yield hub, client


def wait_until(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_client_receives_full_snapshot_on_connect(hub_app):
    hub, client = hub_app
    with client.websocket_connect("/ws") as ws:
        message = ws.receive_json()
    assert message["type"] == "snapshot"
    assert message["data"]["cameras"]["camera_01"]["machine"]["running"] is True
    assert {"type", "machine_id", "camera_id", "timestamp", "seq", "data"} <= set(message)


def test_events_use_structured_envelope_and_machine_id(hub_app):
    hub, client = hub_app
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # snapshot
        hub.publish("person_detection", {"people_inside": 2}, camera_id="camera_07")
        message = ws.receive_json()
    assert message["type"] == "person_detection"
    assert message["machine_id"] == 7 and message["camera_id"] == "camera_07"
    assert message["data"] == {"people_inside": 2}
    assert message["timestamp"].endswith("+00:00")
    assert machine_id_from_camera("camera_12") == 12 and machine_id_from_camera("x") is None


def test_multiple_clients_all_receive_updates(hub_app):
    hub, client = hub_app
    with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b, \
            client.websocket_connect("/ws") as c:
        for ws in (a, b, c):
            assert ws.receive_json()["type"] == "snapshot"
        assert hub.client_count == 3
        hub.publish("machine_status", {"online": False}, camera_id="camera_02")
        for ws in (a, b, c):
            message = ws.receive_json()
            assert message["type"] == "machine_status" and message["data"]["online"] is False


def test_disconnected_clients_are_cleaned_up(hub_app):
    hub, client = hub_app
    with client.websocket_connect("/ws") as a:
        a.receive_json()
        with client.websocket_connect("/ws") as b:
            b.receive_json()
            assert hub.client_count == 2
        assert wait_until(lambda: hub.client_count == 1)
    assert wait_until(lambda: hub.client_count == 0)
    hub.publish("machine_status", {"online": True}, camera_id="camera_01")  # no clients: harmless


def test_ping_and_snapshot_request(hub_app):
    hub, client = hub_app
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "ping", "t": 5})
        assert ws.receive_json()["type"] == "pong"
        ws.send_json({"type": "snapshot_request"})
        assert ws.receive_json()["type"] == "snapshot"
        ws.send_text("not json")  # ignored, connection stays up
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_idle_client_gets_heartbeat(hub_app, monkeypatch):
    hub, client = hub_app
    monkeypatch.setattr(hub_module, "HEARTBEAT_SECONDS", 0.2)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        assert ws.receive_json()["type"] == "heartbeat"


# ------------------------------------------------------------------ slow clients never block others
class StalledSocket:
    """A browser that stopped reading: every send hangs."""
    def __init__(self):
        self.closed = None

    async def send_text(self, _):
        await asyncio.sleep(3600)

    async def close(self, code=1000):
        self.closed = code


class GoodSocket:
    def __init__(self):
        self.received = []

    async def send_text(self, text):
        self.received.append(text)

    async def close(self, code=1000):
        pass


def test_slow_client_is_dropped_and_cannot_block_others(monkeypatch):
    monkeypatch.setattr(hub_module, "CLIENT_QUEUE_SIZE", 8)

    async def scenario():
        hub = RealtimeHub()
        hub.bind_loop(asyncio.get_running_loop())
        slow, fast = StalledSocket(), GoodSocket()
        slow_client = hub_module._Client(slow, 1)
        fast_client = hub_module._Client(fast, 2)
        hub._clients.update({slow_client, fast_client})
        fast_task = asyncio.create_task(hub._sender(fast_client))
        slow_task = asyncio.create_task(hub._sender(slow_client))
        started = time.perf_counter()
        for i in range(200):  # far more than the slow client's queue holds
            hub._fan_out(hub.envelope("person_detection", {"n": i}, camera_id="camera_01"))
            await asyncio.sleep(0)   # in production each publish is its own loop turn
        elapsed = time.perf_counter() - started
        await asyncio.sleep(0.2)
        assert elapsed < 0.5                       # publishing never waited for the slow client
        assert slow_client.dropped and slow.closed == 1013 and slow_client not in hub._clients
        assert fast_client in hub._clients and not fast_client.dropped
        assert len(fast.received) == 200           # the healthy client got everything
        fast_task.cancel()
        slow_task.cancel()

    asyncio.run(scenario())


def test_publish_from_worker_thread_is_cheap(hub_app):
    """publish() is what camera/inference threads may call: it must be microseconds."""
    hub, client = hub_app
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        started = time.perf_counter()
        for i in range(2000):
            hub.publish("person_detection", {"n": i}, camera_id="camera_01")
        per_call_us = (time.perf_counter() - started) / 2000 * 1e6
    assert per_call_us < 500, f"publish took {per_call_us:.0f} us per call"


# ------------------------------------------------------------------ change detection
def test_unchanged_status_is_not_rebroadcast():
    worker = FakeWorker(counts=(1,))
    monitor, hub = make_monitor([worker])
    monitor.prime()
    for _ in range(5):
        monitor._emit_camera_changes(monitor.sample_cameras())
    assert hub.messages == []


def test_person_count_change_publishes_only_person_detection():
    worker = FakeWorker(counts=(0,), allowed=(1,))
    monitor, hub = make_monitor([worker])
    monitor.prime()
    worker.safety.current_zone_counts = [2]
    monitor._emit_camera_changes(monitor.sample_cameras())
    assert hub.types() == ["person_detection"]
    data = hub.messages[0][1]
    assert data["people_inside"] == 2 and data["zones"][0]["present"] == 2 and data["zones"][0]["allowed"] == 1
    hub.clear()
    monitor._emit_camera_changes(monitor.sample_cameras())  # same again -> nothing
    assert hub.messages == []


def test_violation_flag_change_is_pushed():
    worker = FakeWorker(counts=(2,), allowed=(1,))
    monitor, hub = make_monitor([worker])
    monitor.prime()
    worker.safety.active[0] = True
    monitor._emit_camera_changes(monitor.sample_cameras())
    assert hub.types() == ["person_detection"]
    assert hub.messages[0][1]["zones"][0]["violation"]["active"] is True


def test_machine_stop_and_start_and_error():
    worker = FakeWorker()
    monitor, hub = make_monitor([worker])
    monitor.prime()
    worker.running = False
    monitor._emit_camera_changes(monitor.sample_cameras())
    assert hub.types() == ["machine_status", "camera_status", "monitoring_status"]
    assert hub.messages[0][1]["online"] is False
    assert hub.messages[2][1]["state"] == "stopped"
    hub.clear()
    worker.running, worker.error = True, None
    monitor._emit_camera_changes(monitor.sample_cameras())
    assert "monitoring_status" in hub.types()
    assert [m for m in hub.messages if m[0] == "monitoring_status"][0][1]["state"] == "started"
    hub.clear()
    worker.running, worker.error = False, RuntimeError("inference blew up")
    monitor._emit_camera_changes(monitor.sample_cameras())
    status = [m for m in hub.messages if m[0] == "monitoring_status"][0][1]
    assert status["state"] == "error" and "inference blew up" in status["last_error"]


def test_camera_disconnect_and_reconnect_are_pushed():
    worker = FakeWorker()
    monitor, hub = make_monitor([worker])
    monitor.prime()
    worker.reader.connected = False
    monitor._emit_camera_changes(monitor.sample_cameras())
    assert hub.messages == [("camera_status", {"connected": False}, "camera_01")]
    hub.clear()
    worker.reader.connected = True
    monitor._emit_camera_changes(monitor.sample_cameras())
    assert hub.messages == [("camera_status", {"connected": True}, "camera_01")]


def test_phone_detection_state_change_is_pushed():
    worker = FakeWorker()
    monitor, hub = make_monitor([worker])
    monitor.prime()
    worker.latest_persons = [{"id": 4, "phone_detected": True}, {"id": 5, "phone_detected": False}]
    monitor._emit_camera_changes(monitor.sample_cameras())
    assert hub.messages == [("phone_detection", {"phones_detected": 1, "track_ids": [4]}, "camera_01")]


def test_monitor_never_waits_for_the_inference_lock():
    worker = FakeWorker()
    worker.state_lock.acquire()  # inference thread is busy
    try:
        monitor, hub = make_monitor([worker])
        started = time.perf_counter()
        state = monitor.sample_camera(worker)
        assert time.perf_counter() - started < 0.05
        assert state["phone"]["phones_detected"] is None  # skipped, not blocked
    finally:
        worker.state_lock.release()


def test_new_worker_after_start_is_announced():
    monitor, hub = make_monitor([])
    monitor.prime()
    worker = FakeWorker("camera_03")
    monitor.get_workers = lambda: [worker]
    monitor._emit_camera_changes(monitor.sample_cameras())
    assert {"machine_status", "camera_status", "person_detection", "monitoring_status"} <= set(hub.types())
    assert all(m[2] == "camera_03" for m in hub.messages)


def test_snapshot_contains_complete_current_state():
    worker = FakeWorker(counts=(1, 0), allowed=(2, 1))
    monitor, _ = make_monitor([worker])
    snap = monitor.snapshot()
    cam = snap["cameras"]["camera_01"]
    assert cam["machine"]["online"] and cam["camera"]["connected"]
    assert cam["person"]["people_inside"] == 1 and len(cam["person"]["zones"]) == 2
    assert snap["backend"]["online"] is True


# ------------------------------------------------------------------ learning / training changes
class FakeTrainer:
    def __init__(self):
        self.jobs = []

    def list(self, limit=50):
        return list(self.jobs)


class FakeRegistry:
    def __init__(self):
        self.items = []
        self.hist = []

    def versions(self, task=None):
        return [dict(v) for v in self.items]

    def history(self, task=None, limit=100):
        return list(self.hist)[:limit]


@pytest.fixture
def learning(db):
    return SimpleNamespace(db=db, trainer=FakeTrainer(), registry=FakeRegistry())


def job(id=1, status="running", epoch=0, epochs=10, **extra):
    base = {"id": id, "task": "phone", "status": status, "error": None, "dataset_version_id": 1,
            "candidate_version_id": None, "created_at": "t", "started_at": None, "finished_at": None,
            "config": {"epochs": epochs}, "progress": {"epoch": epoch, "epochs": epochs, "device": "cpu",
                                                      "metrics": {"metrics/mAP50-95(B)": 0.1}}}
    base.update(extra)
    return base


def version(id=1, status="candidate", validation_passed=None, **extra):
    state = "validation" if status == "candidate" and validation_passed is None else status
    base = {"id": id, "task": "phone", "version": id, "status": status, "state": state,
            "state_label": state.title(), "validation_passed": validation_passed, "approved_by": None,
            "deployed_at": None}
    base.update(extra)
    return base


def test_training_progress_and_status_changes_are_pushed(learning):
    monitor, hub = make_monitor([], learning)
    monitor.prime()
    learning.trainer.jobs = [job(7, "queued")]
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.types() == ["training_status"] and hub.messages[0][1]["status"] == "queued"
    hub.clear()
    learning.trainer.jobs = [job(7, "running", epoch=1)]
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    data = hub.messages[0][1]
    assert data["status"] == "running" and data["previous_status"] == "queued" and data["epoch"] == 1
    hub.clear()
    monitor._emit_learning_changes(monitor.sample_learning(learning))  # unchanged
    assert hub.messages == []
    learning.trainer.jobs = [job(7, "running", epoch=2)]
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.messages[0][1]["epoch"] == 2 and hub.messages[0][1]["previous_status"] == "running"
    hub.clear()
    learning.trainer.jobs = [job(7, "failed", epoch=2, error="CUDA out of memory")]
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.messages[0][1]["status"] == "failed" and "out of memory" in hub.messages[0][1]["error"]


def test_model_validation_approval_deployment_and_rollback_are_pushed(learning):
    monitor, hub = make_monitor([], learning)
    monitor.prime()
    learning.registry.items = [version(3, "candidate", None)]
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.types() == ["model_status"] and hub.messages[0][1]["state"] == "validation"
    hub.clear()
    learning.registry.items = [version(3, "candidate", True)]            # validation finished
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.messages[0][1]["validation_passed"] is True
    hub.clear()
    learning.registry.items = [version(3, "approved", True, approved_by="sahil")]   # approved
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.messages[0][1]["status"] == "approved" and hub.messages[0][1]["previous_status"] == "candidate"
    hub.clear()
    learning.registry.items = [version(3, "production", True)]            # deployed
    learning.registry.hist = [{"id": 5, "task": "phone", "action": "deploy", "status": "success",
                               "from_version_id": 2, "to_version_id": 3}]
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert set(hub.types()) == {"model_status", "model_deployment"}
    hub.clear()
    learning.registry.hist = [{"id": 6, "task": "phone", "action": "rollback", "status": "success",
                               "from_version_id": 3, "to_version_id": 2}]
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.types() == ["model_deployment"] and hub.messages[0][1]["action"] == "rollback"


def test_collection_counts_pushed_only_when_they_change(learning, tmp_path):
    from helpers import add_image
    monitor, hub = make_monitor([], learning)
    monitor.prime()
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.messages == []
    add_image(learning.db, tmp_path, "camera_01", "s", 1, status="pending")
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.types() == ["collection_status"]
    assert hub.messages[0][1]["pending"] == 1 and hub.messages[0][1]["total"] == 1
    hub.clear()
    monitor._emit_learning_changes(monitor.sample_learning(learning))
    assert hub.messages == []


# ------------------------------------------------------------------ safety events (inference thread hook)
def test_event_log_pushes_detection_and_phone_events(tmp_path):
    hub = RecordingHub()
    monitor = StatusMonitor(hub, lambda: [], lambda: None)
    events = EventManager(tmp_path)
    events.listener = monitor.on_log
    events.log("camera_02", 12.5, "PEOPLE_OVER_ALLOWED_LIMIT", "3;4", "Zone 1 over limit")
    assert hub.types() == ["detection_event"]
    data = hub.messages[0][1]
    assert data["event_type"] == "PEOPLE_OVER_ALLOWED_LIMIT" and data["video_time"] == 12.5
    assert data["track_ids"] == "3;4" and hub.messages[0][2] == "camera_02"
    hub.clear()
    events.log("camera_02", 20.0, "HEAD_DOWN_PHONE_VIOLATION", 9, "phone while head down")
    assert hub.types() == ["detection_event", "phone_detection"]
    assert hub.messages[1][1]["kind"] == "violation"
    assert (tmp_path / "cameras" / "camera_02" / "events.csv").is_file()   # CSV logging unchanged


def test_failing_listener_never_breaks_event_logging(tmp_path):
    events = EventManager(tmp_path)

    def broken(*args):
        raise RuntimeError("websocket layer exploded")

    events.listener = broken
    timestamp = events.log("camera_01", 1.0, "PERSON_ABSENCE_INTERVAL", 1, "x")
    assert timestamp
    assert "PERSON_ABSENCE_INTERVAL" in (tmp_path / "cameras" / "camera_01" / "events.csv").read_text()


def test_video_diagnostics_are_published_and_in_snapshot():
    from realtime.hub import RealtimeHub
    from realtime.monitor import StatusMonitor

    class Diag(FakeWorker):
        def diagnostics(self):
            return {"camera_id": self.camera_id, "frame_age_ms": 42, "inference_ms": 11.0}

    hub = RealtimeHub()
    published = []
    hub.publish = lambda type_, data=None, camera_id=None, machine_id=None: published.append((type_, camera_id, data))
    worker = Diag("camera_07", counts=(0,), allowed=(1,))
    monitor = StatusMonitor(hub, lambda: [worker], lambda: None, get_loop_lag=lambda: (3.0, 9.0))
    snapshot = monitor.snapshot()
    assert snapshot["video"]["camera_07"]["frame_age_ms"] == 42
    assert snapshot["video"]["camera_07"]["loop_lag_ms"] == 3.0 and snapshot["video"]["camera_07"]["loop_lag_max_ms"] == 9.0
    monitor._emit_video()
    assert published and published[0][0] == "video_diagnostics" and published[0][1] == "camera_07"


def test_worker_without_diagnostics_does_not_break_the_monitor():
    from realtime.hub import RealtimeHub
    from realtime.monitor import StatusMonitor
    monitor = StatusMonitor(RealtimeHub(), lambda: [FakeWorker("camera_08", counts=(0,), allowed=(1,))], lambda: None)
    assert monitor.snapshot()["video"] == {}

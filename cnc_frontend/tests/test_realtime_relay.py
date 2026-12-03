"""Dashboard WebSocket relay: browser <-> dashboard <-> (fake) backend.
A real WebSocket server plays the CNC backend so the relay's connect,
snapshot, event forwarding, outage and reconnection paths are all exercised.
"""
import asyncio
import json
import re
import sys
import threading
import time
from pathlib import Path

import pytest
import websockets
from fastapi.testclient import TestClient

FRONTEND = Path(__file__).resolve().parents[1]


class FakeBackend:
    # A tiny WebSocket server on its own thread/loop that speaks the backend protocol.

    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.connections = set()
        self.loop = None
        self.server = None
        self.port = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._start())
        self.ready.set()
        self.loop.run_forever()

    async def _handler(self, ws):
        self.connections.add(ws)
        try:
            await ws.send(json.dumps({"type": "snapshot", "machine_id": None, "camera_id": None,
                                      "timestamp": "t", "seq": 1, "data": self.snapshot}))
            async for _ in ws:
                pass
        finally:
            self.connections.discard(ws)

    async def _start(self, port=0):
        self.server = await websockets.serve(self._handler, "127.0.0.1", port)
        self.port = self.server.sockets[0].getsockname()[1]

    def start(self):
        self.thread.start()
        assert self.ready.wait(5)
        return self

    def push(self, type_, data, camera_id=None):
        message = {"type": type_, "machine_id": int(camera_id[-2:]) if camera_id else None,
                   "camera_id": camera_id, "timestamp": "t", "seq": 2, "data": data}
        asyncio.run_coroutine_threadsafe(self._broadcast(json.dumps(message)), self.loop).result(3)

    async def _broadcast(self, text):
        for ws in list(self.connections):
            await ws.send(text)

    def drop_connections(self):
        asyncio.run_coroutine_threadsafe(self._drop(), self.loop).result(3)

    async def _drop(self):
        for ws in list(self.connections):
            await ws.close(code=1011)

    def stop_listening(self):
        asyncio.run_coroutine_threadsafe(self._stop(), self.loop).result(3)

    async def _stop(self):
        self.server.close()
        await self.server.wait_closed()
        await self._drop()

    def resume_listening(self):
        asyncio.run_coroutine_threadsafe(self._start(self.port), self.loop).result(3)

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)


SNAPSHOT = {"cameras": {"camera_01": {"machine": {"online": True, "running": True, "last_error": None},
                                       "camera": {"connected": True},
                                       "person": {"people_inside": 1, "zones": []},
                                       "phone": {"phones_detected": 0, "track_ids": []}}},
            "training": {"jobs": {}, "running_job_id": None},
            "models": {"versions": {}, "production": {}}, "collection": {"total": 3}, "backend": {"online": True}}


@pytest.fixture
def stack(tmp_path, monkeypatch):
    backend = FakeBackend(json.loads(json.dumps(SNAPSHOT))).start()
    monkeypatch.setenv("CNC_DATABASE_PATH", str(tmp_path / "cnc.sqlite3"))
    monkeypatch.setenv("CNC_BACKEND_URL", f"http://127.0.0.1:{backend.port}")
    sys.path.insert(0, str(FRONTEND))
    for name in [m for m in sys.modules if m.split(".")[0] in ("web", "database", "monitoring", "realtime")]:
        del sys.modules[name]
    from web import app as app_module
    from realtime import relay as relay_module
    monkeypatch.setattr(relay_module, "RECONNECT_MIN", 0.1)
    with TestClient(app_module.app) as client:
        deadline = time.time() + 5
        while not app_module.relay.backend_connected and time.time() < deadline:
            time.sleep(0.02)
        assert app_module.relay.backend_connected, "relay never connected to the fake backend"
        yield client, backend, app_module
    backend.close()
    sys.path.remove(str(FRONTEND))


def wait_until(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def read_until(ws, type_, limit=20):
    for _ in range(limit):
        message = ws.receive_json()
        if message["type"] == type_:
            return message
    raise AssertionError(f"never received {type_}")


def test_browser_gets_initial_snapshot_with_complete_status(stack):
    client, backend, _ = stack
    with client.websocket_connect("/ws") as ws:
        message = ws.receive_json()
    assert message["type"] == "snapshot"
    assert message["data"]["backend_connected"] is True
    assert message["data"]["cameras"]["camera_01"]["person"]["people_inside"] == 1
    assert message["data"]["collection"]["total"] == 3


def test_backend_events_are_forwarded_to_every_browser(stack):
    client, backend, _ = stack
    with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b:
        a.receive_json(); b.receive_json()
        backend.push("person_detection", {"people_inside": 4, "zones": []}, "camera_01")
        for ws in (a, b):
            message = read_until(ws, "person_detection")
            assert message["data"]["people_inside"] == 4 and message["machine_id"] == 1


def test_late_joiner_sees_state_with_earlier_events_applied(stack):
    client, backend, app_module = stack
    with client.websocket_connect("/ws") as early:
        early.receive_json()
        backend.push("machine_status", {"online": False, "running": False, "last_error": "x"}, "camera_01")
        backend.push("training_status", {"id": 3, "status": "running", "epoch": 2, "epochs": 5}, None)
        read_until(early, "training_status")
    with client.websocket_connect("/ws") as late:
        snap = late.receive_json()
    assert snap["data"]["cameras"]["camera_01"]["machine"]["online"] is False
    assert snap["data"]["training"]["jobs"]["3"]["epoch"] == 2
    assert snap["data"]["training"]["running_job_id"] == 3


def test_detection_event_is_enriched_with_machine_name(stack):
    client, backend, app_module = stack
    from database.db import create_machine
    machine_id = create_machine("Lathe 7", "rtsp://cam/1", 1, 120, 300, {"zone_1": 1})
    camera = f"camera_{machine_id:02d}"
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        backend.push("detection_event", {"event_type": "PEOPLE_OVER_ALLOWED_LIMIT", "details": "d"}, camera)
        message = read_until(ws, "detection_event")
    assert message["data"]["machine_name"] == "Lathe 7"


def test_backend_outage_is_announced_then_fresh_snapshot_on_return(stack):
    client, backend, app_module = stack
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        backend.stop_listening()                      # backend goes away
        down = read_until(ws, "backend_status")
        assert down["data"]["connected"] is False
        assert wait_until(lambda: app_module.relay.backend_connected is False)
        # a browser joining during the outage is told the data is not live
        with client.websocket_connect("/ws") as during:
            assert during.receive_json()["data"]["backend_connected"] is False
        backend.snapshot["cameras"]["camera_01"]["person"]["people_inside"] = 9
        backend.resume_listening()                    # backend returns
        snap = read_until(ws, "snapshot")             # relay reconnected: browsers resync
        assert snap["data"]["backend_connected"] is True
        assert snap["data"]["cameras"]["camera_01"]["person"]["people_inside"] == 9


def test_relay_reconnects_after_backend_drops_the_connection(stack):
    client, backend, app_module = stack
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        backend.drop_connections()
        assert read_until(ws, "backend_status")["data"]["connected"] is False
        assert read_until(ws, "snapshot")["data"]["backend_connected"] is True


def test_disconnected_browsers_are_cleaned_up(stack):
    client, backend, app_module = stack
    clients = app_module.relay.clients
    with client.websocket_connect("/ws") as a:
        a.receive_json()
        with client.websocket_connect("/ws") as b:
            b.receive_json()
            assert clients.client_count == 2
        assert wait_until(lambda: clients.client_count == 1)
    assert wait_until(lambda: clients.client_count == 0)


def test_cross_site_websocket_is_rejected(stack, caplog):
    client, backend, _ = stack
    from starlette.websockets import WebSocketDisconnect
    import logging
    with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
            with pytest.raises(WebSocketDisconnect) as info:
                ws.receive_json()
    assert info.value.code == 1008
    assert "does not match Host" in caplog.text
    with client.websocket_connect("/ws", headers={"origin": "http://testserver"}) as ws:
        assert ws.receive_json()["type"] == "snapshot"


def test_origin_policy():
    from realtime.manager import origin_decision
    assert origin_decision(None, "x:8000")[0]
    assert origin_decision("http://127.0.0.1:8000", "127.0.0.1:8000")[0]
    assert origin_decision("http://localhost:8000", "127.0.0.1:8000")[0]      # loopback alias
    assert origin_decision("http://[::1]:8000", "localhost:8000")[0]
    assert not origin_decision("http://localhost:9999", "127.0.0.1:8000")[0]   # other port
    assert not origin_decision("https://evil.example", "127.0.0.1:8000")[0]
    assert not origin_decision("http://evil.example:8000", "localhost:8000")[0]


def test_allowed_origins_env(monkeypatch):
    from realtime.manager import origin_decision
    assert not origin_decision("https://cnc.corp", "10.0.0.5:8000")[0]
    monkeypatch.setenv("CNC_WS_ALLOWED_ORIGINS", "https://cnc.corp, other.corp:8443")
    assert origin_decision("https://cnc.corp", "10.0.0.5:8000")[0]
    assert origin_decision("https://other.corp:8443", "10.0.0.5:8000")[0]


def test_heartbeat_keeps_idle_browsers_alive(stack, monkeypatch):
    client, backend, _ = stack
    from realtime import manager
    monkeypatch.setattr(manager, "HEARTBEAT_SECONDS", 0.2)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        assert ws.receive_json()["type"] == "heartbeat"


def test_rest_endpoints_keep_working(stack, monkeypatch):
    client, backend, app_module = stack
    monkeypatch.setattr(app_module.manager, "events", lambda *a, **k: [])
    assert client.get("/").status_code == 200
    assert client.get("/ai-models").status_code == 200
    from database.db import get_machine
    monkeypatch.setattr(app_module.manager, "status", lambda mid: {"running": False, "people_inside": 0,
                                                                   "zones": [], "last_error": None})
    monkeypatch.setattr(app_module.manager, "zones_status", lambda mid: {"saved": False})
    sent = []
    monkeypatch.setattr(app_module.manager, "stop", lambda mid: sent.append(mid))
    monkeypatch.setattr(app_module.manager, "events", lambda *a, **k: [])
    created = client.post("/machines", data={"name": "M", "rtsp_url": "rtsp://cam/1", "max_persons": 1},
                          follow_redirects=False)
    assert created.status_code == 303
    machine_id = 1
    assert get_machine(machine_id)["name"] == "M"
    assert client.get(f"/machines/{machine_id}/monitor").status_code == 200
    assert client.post(f"/machines/{machine_id}/stop", follow_redirects=False).status_code == 303
    assert sent == [machine_id]
    # the status-polling endpoint and the always-failing /start route are gone
    assert client.get(f"/api/machines/{machine_id}/status").status_code == 404
    assert client.post(f"/machines/{machine_id}/start").status_code in (404, 405)


# old polling is really gone
def test_pages_no_longer_poll_rest_for_status():
    templates = FRONTEND / "templates"
    static = FRONTEND / "static"
    dashboard = (templates / "dashboard.html").read_text()
    assert "/api/machines/${" not in dashboard and "setInterval" not in dashboard
    assert "refreshes every 2s" not in dashboard
    ai_js = (static / "ai_models.js").read_text()
    assert "setInterval" not in ai_js
    assert 'api("training")' in ai_js  # on-demand loading stays; only the timer was removed
    for page in ("dashboard.html", "machine_preview.html", "ai_models.html"):
        assert "/static/realtime.js" in (templates / page).read_text()
        assert "data-rt-indicator" in (templates / page).read_text()


def test_client_script_has_backoff_snapshot_resync_and_single_connection_guard():
    js = (FRONTEND / "static" / "realtime.js").read_text()
    assert "if (window.CNCRealtime) return;" in js                 # no duplicate connections
    assert "Math.pow(2, attempts)" in js and "BACKOFF_MAX_MS" in js  # exponential backoff
    for label in ("Connected", "Reconnecting", "Disconnected"):
        assert label in js
    assert re.search(r'on\("snapshot"', (FRONTEND / "templates" / "dashboard.html").read_text())


def test_video_diagnostics_are_cached_for_new_browsers():
    from realtime.relay import apply_event, empty_state
    state = empty_state()
    apply_event(state, {"type": "video_diagnostics", "camera_id": "camera_01", "data": {"frame_age_ms": 70}})
    assert state["video"]["camera_01"]["frame_age_ms"] == 70


class _Blocking:
    """Counts how long the event loop is blocked while the 'backend' takes seconds to answer."""


def test_slow_backend_start_does_not_freeze_the_event_loop(stack, monkeypatch):
    import asyncio, time
    client, backend, app_module = stack
    from database.db import create_machine
    create_machine("M", "rtsp://x/y", 1, 120, 300, {"zone_1": 1})
    calls = []
    monkeypatch.setattr(app_module.manager, "start", lambda machine: (time.sleep(0.6), calls.append(1)))
    monkeypatch.setattr(app_module, "set_active", lambda *a, **k: None)
    lags = []

    async def probe(stop):
        while not stop.is_set():
            t = time.monotonic(); await asyncio.sleep(0.02); lags.append(time.monotonic() - t - 0.02)

    async def scenario():
        import httpx
        stop = asyncio.Event()
        task = asyncio.create_task(probe(stop))
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            r = await c.post("/machines/1/start-monitoring", json={"zones": []})
        stop.set(); await task
        return r.status_code
    assert asyncio.run(scenario()) == 200 and calls
    assert max(lags) < 0.25, f"event loop was blocked for {max(lags)*1000:.0f} ms while the backend call ran"


def test_backend_loss_keeps_last_known_cameras_and_flags_the_link(monkeypatch):
    # A dropped dashboard->backend link must not make running cameras look stopped to new browsers.
    import asyncio
    import json
    import websockets
    from realtime import relay as relay_module

    async def scenario():
        async def backend(ws):
            await ws.send(json.dumps({"type": "snapshot", "data": {"cameras": {"camera_01": {
                "machine": {"running": True}, "person": {"people_inside": 2, "zones": []}}}}}))
            await asyncio.sleep(0.2)               # then the backend "dies"
        server = await websockets.serve(backend, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(relay_module, "RECONNECT_MIN", 5.0)
        relay = relay_module.BackendRelay(f"http://127.0.0.1:{port}")
        relay.start()
        await asyncio.sleep(0.2)
        assert relay.snapshot_message()["data"]["backend_connected"] is True
        await asyncio.sleep(0.6)
        snap = relay.snapshot_message()["data"]
        await relay.stop(); server.close(); await server.wait_closed()
        return snap

    snap = asyncio.run(scenario())
    assert snap["backend_connected"] is False
    assert snap["cameras"]["camera_01"]["machine"]["running"] is True, "last known state must survive the outage"

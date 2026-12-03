"""validate_hardware.py discovery, against the real backend code (monitoring.api) with simulated cameras."""
import importlib.util
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, WebSocket

BACKEND = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vh", BACKEND / "scripts" / "validate_hardware.py")
vh = importlib.util.module_from_spec(spec); spec.loader.exec_module(vh)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def wait_http(url, tries=80):
    for _ in range(tries):
        try:
            urllib.request.urlopen(url, timeout=1); return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"{url} never came up")


@pytest.fixture(scope="module")
def real_backend():
    port = free_port()
    proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name("_sim_backend.py")), str(BACKEND), str(port),
                             "cam_171_kafo", "cam_192_lathe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_http(f"http://127.0.0.1:{port}/health"); time.sleep(1.5)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate(); proc.wait(5)


def serve(app):
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    wait_http(f"http://127.0.0.1:{port}/health")
    return f"http://127.0.0.1:{port}", server


@pytest.fixture
def old_backend():
    """An older build: no /ws route, no diagnostics; /status exists (the real endpoint's shape)."""
    app = FastAPI()
    app.get("/health")(lambda: {"ok": True})
    app.get("/detection/{c}/status")(lambda c: {"camera_id": c, "running": c in ("camera_07", "camera_12")})
    url, server = serve(app); yield url; server.should_exit = True


@pytest.fixture
def refusing_ws_backend():
    """Current API, but /ws closes before accepting (what a policy rejection looks like: HTTP 403)."""
    app = FastAPI()
    app.get("/health")(lambda: {"ok": True})
    from fastapi import HTTPException

    @app.get("/detection/{c}/diagnostics")
    def d(c): raise HTTPException(404, "Detection camera is not running")

    @app.websocket("/ws")
    async def ws(websocket: WebSocket): await websocket.close(code=1008)
    url, server = serve(app); yield url; server.should_exit = True


def test_discovers_real_camera_ids_from_the_real_backend(real_backend):
    ids, source, notes = vh.discover_cameras(real_backend)
    assert ids == ["cam_171_kafo", "cam_192_lathe"] and "/ws snapshot" in source and notes == []
    assert [vh.probe(real_backend, c) for c in ids] == ["running", "running"]


def test_unknown_camera_is_stopped_not_unreachable(real_backend):
    assert vh.probe(real_backend, "cam_nope") == "stopped"


def test_wrong_backend_port_is_a_connection_error_not_no_camera():
    with pytest.raises(vh.DiscoveryError) as e:
        vh.discover_cameras(f"http://127.0.0.1:{free_port()}")
    assert "does not answer HTTP" in str(e.value) and "connection problem" in str(e.value)


def test_403_from_a_backend_without_ws_is_diagnosed_and_falls_back_to_rest(old_backend):
    with pytest.raises(vh.DiscoveryError) as e:
        vh.discover_cameras_ws(old_backend)
    assert "HTTP 403" in str(e.value) and "OLDER BUILD" in str(e.value)
    ids, source, notes = vh.discover_cameras(old_backend)
    assert ids == ["camera_07", "camera_12"] and "REST fallback" in source and "OLDER BUILD" in notes[0]
    assert vh.probe(old_backend, "camera_07") == "no-diagnostics"      # 404 without 'not running': no such endpoint


def test_403_from_a_current_backend_is_reported_as_a_policy_rejection(refusing_ws_backend):
    with pytest.raises(vh.DiscoveryError) as e:
        vh.discover_cameras(refusing_ws_backend)
    assert "HTTP 403" in str(e.value) and "OLDER BUILD" not in str(e.value) and "refused the handshake" in str(e.value)


def test_backend_that_accepts_but_never_answers_times_out_with_a_clear_error():
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(5); port = srv.getsockname()[1]
    try:
        t = time.time()
        with pytest.raises(vh.DiscoveryError) as e:
            vh.discover_cameras_ws(f"http://127.0.0.1:{port}", timeout=1)
        assert time.time() - t < 6 and "does not answer HTTP" in str(e.value)
    finally:
        srv.close()


def test_script_end_to_end_one_camera_writes_json(real_backend, tmp_path):
    r = subprocess.run([sys.executable, str(BACKEND / "scripts" / "validate_hardware.py"), "--backend", real_backend,
                        "--cameras", "cam_171_kafo", "--minutes", "0.1", "--interval", "1", "--label", str(tmp_path / "1cam")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr + r.stdout
    import json
    assert list(json.load(open(tmp_path / "1cam.json"))["per_camera"]) == ["cam_171_kafo"]


def test_script_on_old_backend_names_the_running_cameras_and_fabricates_nothing(old_backend, tmp_path):
    r = subprocess.run([sys.executable, str(BACKEND / "scripts" / "validate_hardware.py"), "--backend", old_backend,
                        "--minutes", "0.1", "--label", str(tmp_path / "x")], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "camera_07, camera_12" in r.stderr + r.stdout and "No measurements were made" in r.stderr + r.stdout
    assert not (tmp_path / "x.json").exists()

"""Dashboard + AI Model Management pages work without any login."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

FRONTEND = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CNC_DATABASE_PATH", str(tmp_path / "cnc.sqlite3"))
    monkeypatch.setenv("CNC_BACKEND_URL", "http://127.0.0.1:9")  # nothing listens here
    sys.path.insert(0, str(FRONTEND))
    for name in [m for m in sys.modules if m.split(".")[0] in ("web", "database", "monitoring")]:
        del sys.modules[name]
    from web import app as app_module
    with TestClient(app_module.app) as c:
        yield c
    sys.path.remove(str(FRONTEND))


def test_dashboard_opens_without_login_and_links_ai_models(client, monkeypatch):
    from web import app as app_module
    # The dashboard has always required the backend for its events list.
    monkeypatch.setattr(app_module.manager, "events", lambda *a, **k: [])
    r = client.get("/")
    assert r.status_code == 200
    assert 'href="/ai-models"' in r.text
    # (The dashboard's existing camera-credentials dialog is unrelated to login.)
    assert "/admin/login" not in r.text and "cnc_admin" not in r.text


def test_ai_models_page_needs_no_login(client):
    r = client.get("/ai-models")
    assert r.status_code == 200
    assert "AI Model Management" in r.text and "/static/ai_models.js" in r.text
    assert client.get("/static/ai_models.js").status_code == 200


def test_no_login_routes_or_session_cookies(client):
    assert client.get("/admin/login").status_code == 404
    assert client.post("/admin/login").status_code in (404, 405)
    r = client.get("/ai-models")
    assert "set-cookie" not in {k.lower() for k in r.headers}
    from web import learning
    assert not hasattr(learning, "auth")
    assert not (FRONTEND / "web" / "auth.py").exists()


def test_proxy_blocks_cross_site_writes_and_reports_backend_down(client):
    # Writes without the header a cross-site form cannot send are refused.
    assert client.post("/ai-models/api/retention/run").status_code == 403
    # Backend not running -> clear 502 instead of a crash.
    r = client.get("/ai-models/api/overview")
    assert r.status_code == 502 and "backend unavailable" in r.json()["detail"]


def test_proxy_forwards_name_and_body(client, monkeypatch):
    captured = {}

    class FakeResponse:
        status = 200
        headers = {"content-type": "application/json"}

        def read(self):
            return json.dumps({"ok": True}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        captured.update(url=req.full_url, method=req.get_method(), data=req.data,
                        actor=req.headers.get("X-admin-user"))
        return FakeResponse()

    from web import learning
    monkeypatch.setattr(learning, "urlopen", fake_urlopen)
    r = client.post("/ai-models/api/images/5/approve?x=1", json={"note": "fine"},
                    headers={"X-Requested-With": "fetch", "X-Admin-User": "Sahil"})
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert captured["url"].endswith("/learning/images/5/approve?x=1")
    assert captured["method"] == "POST" and json.loads(captured["data"]) == {"note": "fine"}
    assert captured["actor"] == "Sahil"


import asyncio
import json
import logging
import time
from urllib.parse import urlsplit, urlunsplit

from fastapi import APIRouter, WebSocket

from .manager import ClientManager, utc_iso

logger = logging.getLogger("uvicorn.error")

RECONNECT_MIN = 1.0
RECONNECT_MAX = 10.0
REJECTED_RECONNECT = 30.0   # backend answered but refused /ws: retrying fast will not help
LOG_REPEAT_SECONDS = 60.0

CAMERA_GROUPS = {
    "machine_status": "machine",
    "camera_status": "camera",
    "person_detection": "person",
    "phone_detection": "phone",
}


def backend_ws_url(backend_url):
    parts = urlsplit(backend_url)
    scheme = "wss" if parts.scheme == "https" else "ws"
    return urlunsplit((scheme, parts.netloc, "/ws", "", ""))


def empty_state():
    return {"cameras": {}, "training": {"jobs": {}, "running_job_id": None},
            "models": {"versions": {}, "production": {}}, "collection": {}, "hardware": None, "video": {}}


def apply_event(state, message):
    kind = message.get("type")
    data = message.get("data") or {}
    camera_id = message.get("camera_id")
    if kind in CAMERA_GROUPS and camera_id:
        state.setdefault("cameras", {}).setdefault(camera_id, {})[CAMERA_GROUPS[kind]] = data
    elif kind == "training_status" and "id" in data:
        training = state.setdefault("training", {"jobs": {}, "running_job_id": None})
        training["jobs"][str(data["id"])] = {k: v for k, v in data.items() if k != "previous_status"}
        running = [j["id"] for j in training["jobs"].values() if j.get("status") == "running"]
        training["running_job_id"] = running[0] if running else None
        if training["running_job_id"] is None:
            state["hardware"] = None
    elif kind == "model_status" and "id" in data:
        models = state.setdefault("models", {"versions": {}, "production": {}})
        version = {k: v for k, v in data.items() if k not in ("previous_status", "previous_state")}
        models["versions"][str(data["id"])] = version
        models["production"] = {v["task"]: v["id"] for v in models["versions"].values()
                                if v.get("status") == "production"}
    elif kind == "model_deployment":
        state.setdefault("models", {"versions": {}, "production": {}})["last_deployment"] = data
    elif kind == "collection_status":
        state["collection"] = data
    elif kind == "video_diagnostics" and camera_id:
        state.setdefault("video", {})[camera_id] = data
    elif kind == "training_hardware":
        state["hardware"] = data
    return state


class BackendRelay:
    def __init__(self, backend_url, machine_names=None):
        self.url = backend_ws_url(backend_url)
        self.machine_names = machine_names  # callable() -> {camera_id: name}
        self.state = empty_state()
        self.backend_connected = False
        self.clients = ClientManager(self.snapshot_message)
        self._task = None
        self._last_log_reason = None
        self._last_log_at = 0.0
        self._names = {}
        self._names_at = 0.0

    # -- snapshot served to browsers 
    def snapshot_message(self):
        data = dict(self.state, backend_connected=self.backend_connected)
        return {"type": "snapshot", "machine_id": None, "camera_id": None,
                "timestamp": utc_iso(), "seq": 0, "data": data}

    def _machine_name(self, camera_id):
        if self.machine_names is None:
            return None
        if time.monotonic() - self._names_at > 5:
            try:
                self._names = self.machine_names()
            except Exception:
                self._names = {}
            self._names_at = time.monotonic()
        return self._names.get(camera_id)

    # -- lifecycle 
    def start(self):
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self):
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except BaseException:
                pass
            self._task = None
        await self.clients.close_all()

    def _set_backend(self, connected, reason=None):
        changed = connected != self.backend_connected
        self.backend_connected = connected
        if changed:
            self.clients.broadcast({"type": "backend_status", "machine_id": None, "camera_id": None,
                                    "timestamp": utc_iso(), "seq": 0,
                                    "data": {"connected": connected, "reason": reason}})

    @staticmethod
    def _http_status(exc):
        """HTTP status of a refused WebSocket handshake (websockets >= 14 and older releases)."""
        response = getattr(exc, "response", None)
        return getattr(response, "status_code", None) or getattr(exc, "status_code", None)

    def _log_down(self, reason, hint=None):
        """Log a failure once, then at most once a minute (the relay retries forever)."""
        now = time.monotonic()
        if reason != self._last_log_reason or now - self._last_log_at > LOG_REPEAT_SECONDS:
            self._last_log_reason, self._last_log_at = reason, now
            logger.warning("Realtime[dashboard->backend]: stream %s unavailable: %s%s", self.url, reason,
                           (" -- " + hint) if hint else "")

    async def _run(self):
        import websockets  # shipped with uvicorn[standard]
        delay = RECONNECT_MIN
        while True:
            hint = None
            try:
                logger.debug("Realtime[dashboard->backend]: connecting to %s", self.url)
                async with websockets.connect(self.url, ping_interval=20, ping_timeout=20,
                                              max_size=2 ** 20, open_timeout=5) as backend:
                    delay = RECONNECT_MIN
                    logger.info("Realtime[dashboard->backend]: connected to %s", self.url)
                    self._last_log_reason = None
                    async for raw in backend:
                        self._handle(raw)
                reason = "backend closed the connection"
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # refused, reset, timeout, bad frame, rejected handshake ...
                status = self._http_status(exc)
                if status in (403, 404):
                    reason = "HTTP %s on /ws" % status
                    hint = ("the backend is reachable but has no /ws route, so it is probably still "
                            "running the pre-WebSocket code: stop and restart it")
                    delay = max(delay, REJECTED_RECONNECT)
                elif status:
                    reason = "HTTP %s on /ws" % status
                else:
                    reason = f"{exc.__class__.__name__}: {exc}"
            self._log_down(reason, hint)
            # Link is down. Keep the last known state (new browsers still see which cameras were running);
            # snapshots carry backend_connected=false so pages show it as possibly stale, not as stopped.
            self._set_backend(False, reason)
            await asyncio.sleep(delay)
            delay = min(delay * 2, RECONNECT_MAX if hint is None else REJECTED_RECONNECT)

    def _handle(self, raw):
        try:
            message = json.loads(raw)
        except ValueError:
            return
        kind = message.get("type")
        if kind in ("heartbeat", "pong"):
            return  # each hop keeps its own heartbeat
        if kind == "snapshot":
            self.state = dict(empty_state(), **(message.get("data") or {}))
            self.state.pop("backend", None)
            self.backend_connected = True
            self.clients.broadcast(self.snapshot_message())  # every browser resyncs
            return
        apply_event(self.state, message)
        if kind == "detection_event":
            name = self._machine_name(message.get("camera_id"))
            if name:
                message["data"]["machine_name"] = name
        self.clients.broadcast(message)


def create_realtime_router(relay):
    router = APIRouter()

    @router.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        await relay.clients.serve(websocket)

    return router

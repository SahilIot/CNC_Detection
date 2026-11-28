
import asyncio
import itertools
import json
import logging
import os
from datetime import datetime, timezone
from urllib.parse import urlsplit

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger("uvicorn.error")

CLIENT_QUEUE_SIZE = 256
SEND_TIMEOUT_SECONDS = 5.0
HEARTBEAT_SECONDS = 15.0


def utc_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


def _split_host(netloc):
    """'localhost:8000' -> ('localhost', '8000'); '[::1]:8000' -> ('[::1]', '8000')."""
    netloc = netloc.lower().strip()
    if netloc.startswith("["):
        host, _, rest = netloc.partition("]")
        return host + "]", rest.lstrip(":")
    host, _, port = netloc.partition(":")
    return host, port


def extra_allowed_origins():
    """Hosts a deployment trusts in addition to 'same host' (CNC_WS_ALLOWED_ORIGINS=a.example.com,http://b:8000)."""
    raw = os.environ.get("CNC_WS_ALLOWED_ORIGINS", "")
    allowed = set()
    for item in raw.split(","):
        item = item.strip().lower().rstrip("/")
        if item:
            allowed.add(urlsplit(item).netloc if "://" in item else item)
    return allowed


def origin_decision(origin, host):
    """Return (allowed, reason). Cross-site pages are refused; same-site pages are not.

    Allowed: no Origin header (non-browser client), Origin host == Host header,
    loopback names (localhost / 127.0.0.1 / ::1) on the same port, or a host listed in
    CNC_WS_ALLOWED_ORIGINS (needed behind a proxy that rewrites the Host header).
    """
    if not origin:
        return True, "no Origin header"
    origin_netloc = urlsplit(origin).netloc.lower()
    host = (host or "").lower()
    if origin_netloc == host:
        return True, "same origin"
    o_host, o_port = _split_host(origin_netloc)
    h_host, h_port = _split_host(host)
    if o_host in LOOPBACK_HOSTS and h_host in LOOPBACK_HOSTS and o_port == h_port:
        return True, "loopback alias"
    if origin_netloc in extra_allowed_origins():
        return True, "listed in CNC_WS_ALLOWED_ORIGINS"
    return False, "Origin %r does not match Host %r" % (origin_netloc, host)


def origin_allowed(websocket: WebSocket):
    return origin_decision(websocket.headers.get("origin"), websocket.headers.get("host"))[0]


class _Client:
    __slots__ = ("websocket", "queue", "dropped", "id")

    def __init__(self, websocket, client_id):
        self.websocket = websocket
        self.queue = asyncio.Queue(maxsize=CLIENT_QUEUE_SIZE)
        self.dropped = False
        self.id = client_id


class ClientManager:
    def __init__(self, snapshot_provider):
        self._clients = set()
        self._ids = itertools.count(1)
        self.snapshot_provider = snapshot_provider  # callable() -> message dict (sync, cheap)

    @property
    def client_count(self):
        return len(self._clients)

    def broadcast(self, message):
        for client in list(self._clients):
            if client.dropped:
                continue
            try:
                client.queue.put_nowait(message)
            except asyncio.QueueFull:
                client.dropped = True
                logger.warning("Realtime[browser->dashboard]: browser %s is too slow; dropping it", client.id)
                asyncio.get_running_loop().create_task(self._drop(client, 1013))

    async def _drop(self, client, code=1000):
        self._clients.discard(client)
        client.dropped = True
        try:
            await client.websocket.close(code=code)
        except Exception:
            pass

    async def close_all(self):
        for client in list(self._clients):
            await self._drop(client, 1001)

    async def _send(self, client, message):
        await asyncio.wait_for(client.websocket.send_text(json.dumps(message, default=str)),
                               SEND_TIMEOUT_SECONDS)

    async def _sender(self, client):
        while not client.dropped:
            try:
                message = await asyncio.wait_for(client.queue.get(), HEARTBEAT_SECONDS)
            except asyncio.TimeoutError:
                message = {"type": "heartbeat", "machine_id": None, "camera_id": None,
                           "timestamp": utc_iso(), "seq": 0, "data": {"clients": len(self._clients)}}
            await self._send(client, message)

    async def serve(self, websocket: WebSocket):
        peer = "%s:%s" % (websocket.client.host, websocket.client.port) if websocket.client else "unknown"
        allowed, why = origin_decision(websocket.headers.get("origin"), websocket.headers.get("host"))
        if not allowed:
            # Accept, then close with a policy-violation code: a browser sees a clear close code
            # (1008) instead of an anonymous HTTP 403, and the server log says why.
            logger.warning("Realtime[browser->dashboard]: refused WebSocket from %s: %s. If the dashboard is behind a proxy "
                           "or alias, add the page's origin to CNC_WS_ALLOWED_ORIGINS", peer, why)
            await websocket.accept()
            await websocket.close(code=1008, reason="origin not allowed")
            return
        logger.debug("Realtime[browser->dashboard]: connection attempt from %s (%s)", peer, why)
        await websocket.accept()
        client = _Client(websocket, next(self._ids))
        self._clients.add(client)  # register first so nothing is missed after the snapshot
        logger.info("Realtime[browser->dashboard]: browser %s connected from %s (%d connected)", client.id, peer, len(self._clients))
        sender = None
        end_reason = "disconnected"
        try:
            await self._send(client, self.snapshot_provider())
            sender = asyncio.create_task(self._sender(client))
            sender.add_done_callback(
                lambda task, c=client: None if task.cancelled() else asyncio.ensure_future(self._drop(c)))
            while True:
                raw = await websocket.receive_text()
                try:
                    request = json.loads(raw)
                except ValueError:
                    continue
                kind = request.get("type") if isinstance(request, dict) else None
                if kind == "ping":
                    client.queue.put_nowait({"type": "pong", "machine_id": None, "camera_id": None,
                                             "timestamp": utc_iso(), "seq": 0,
                                             "data": {"client_time": request.get("t")}})
                elif kind == "snapshot_request":
                    client.queue.put_nowait(self.snapshot_provider())
        except WebSocketDisconnect as exc:
            end_reason = "disconnected (code %s)" % exc.code
        except (asyncio.CancelledError, asyncio.TimeoutError, asyncio.QueueFull):
            end_reason = "dropped (too slow or timed out)"
        except Exception:
            end_reason = "error"
            logger.warning("Realtime[browser->dashboard]: browser %s ended with an unexpected error", client.id, exc_info=True)
        finally:
            logger.info("Realtime[browser->dashboard]: browser %s %s (%d connected)", client.id, end_reason,
                        max(len(self._clients) - 1, 0))
            self._clients.discard(client)
            client.dropped = True
            if sender is not None:
                sender.cancel()
                try:
                    await sender
                except BaseException:
                    pass
            try:
                await websocket.close()
            except Exception:
                pass

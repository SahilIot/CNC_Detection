
import asyncio
import itertools
import json
import logging
from datetime import datetime, timezone
from urllib.parse import urlsplit

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

CLIENT_QUEUE_SIZE = 256
SEND_TIMEOUT_SECONDS = 5.0
HEARTBEAT_SECONDS = 15.0


def utc_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def origin_allowed(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    if not origin:
        return True  # non-browser client (scripts, tests)
    return urlsplit(origin).netloc.lower() == websocket.headers.get("host", "").lower()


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
                logger.warning("Dashboard client %s is too slow; dropping it", client.id)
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
        if not origin_allowed(websocket):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        client = _Client(websocket, next(self._ids))
        self._clients.add(client)  # register first so nothing is missed after the snapshot
        sender = None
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
        except (WebSocketDisconnect, asyncio.CancelledError, asyncio.TimeoutError, asyncio.QueueFull):
            pass
        except Exception:
            logger.debug("Dashboard client %s ended with an error", client.id, exc_info=True)
        finally:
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

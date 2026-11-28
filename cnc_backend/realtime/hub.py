# Real-ime Websocet communication system
import asyncio
import itertools
import json
import logging
import threading
from datetime import datetime, timezone

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

# 'uvicorn.error' is the logger uvicorn configures, so these lines show up in the console.
logger = logging.getLogger("uvicorn.error")

CLIENT_QUEUE_SIZE = 256        # messages a client may lag behind before it is dropped
SEND_TIMEOUT_SECONDS = 5.0     # a client that cannot accept a message within this is dropped
HEARTBEAT_SECONDS = 15.0       # idle clients get a heartbeat so half-open links are noticed

# Extracts machine ID from a camera ID
def machine_id_from_camera(camera_id):
    try:
        return int(str(camera_id).rsplit("_", 1)[-1])
    except (TypeError, ValueError):
        return None


def utc_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

# This represents one connected dashboard client
class _Client:
    __slots__ = ("websocket", "queue", "dropped", "id")

    def __init__(self, websocket, client_id):
        self.websocket = websocket
        self.queue = asyncio.Queue(maxsize=CLIENT_QUEUE_SIZE)
        self.dropped = False
        self.id = client_id


class RealtimeHub:
    def __init__(self, snapshot_provider=None):
        self._loop = None
        self._clients = set()
        self._ids = itertools.count(1)
        self._seq = itertools.count(1)
        self._seq_lock = threading.Lock()
        self.snapshot_provider = snapshot_provider  # callable() -> dict (runs in a worker thread)

    #  lifecycle 
    def bind_loop(self, loop):
        self._loop = loop

    async def close_all(self):
        for client in list(self._clients):
            await self._drop(client, code=1001)

    @property
    def client_count(self):
        return len(self._clients)

    #  publishing (any thread) 
    def envelope(self, type_, data=None, camera_id=None, machine_id=None):
        if machine_id is None and camera_id is not None:
            machine_id = machine_id_from_camera(camera_id)
        with self._seq_lock:
            seq = next(self._seq)
        return {"type": type_, "machine_id": machine_id, "camera_id": camera_id,
                "timestamp": utc_iso(), "seq": seq, "data": data if data is not None else {}}

    def publish(self, type_, data=None, camera_id=None, machine_id=None):
        if not self._clients:
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        message = self.envelope(type_, data, camera_id, machine_id)
        try:
            loop.call_soon_threadsafe(self._fan_out, message)
        except RuntimeError:  # loop is shutting down
            pass

    def _fan_out(self, message):
        for client in list(self._clients):
            if client.dropped:
                continue
            try:
                client.queue.put_nowait(message)
            except asyncio.QueueFull:
                # The client cannot keep up. Cut it loose; it will reconnect and resync.
                client.dropped = True
                logger.warning("Realtime client %s is too slow; dropping it", client.id)
                self._loop.create_task(self._drop(client, code=1013))

    # -- per-connection handling (event loop)
    async def _drop(self, client, code=1000):
        self._clients.discard(client)
        client.dropped = True
        try:
            await client.websocket.close(code=code)
        except Exception:
            pass

    async def _send(self, client, message):
        await asyncio.wait_for(client.websocket.send_text(json.dumps(message, default=str)),
                               SEND_TIMEOUT_SECONDS)

    async def build_snapshot(self):
        data = {}
        if self.snapshot_provider is not None:
            data = await asyncio.get_running_loop().run_in_executor(None, self.snapshot_provider)
        return self.envelope("snapshot", data)

    async def _sender(self, client):
        while not client.dropped:
            try:
                message = await asyncio.wait_for(client.queue.get(), HEARTBEAT_SECONDS)
            except asyncio.TimeoutError:
                message = self.envelope("heartbeat", {"clients": len(self._clients)})
            await self._send(client, message)

    async def serve(self, websocket: WebSocket):
        peer = "%s:%s" % (websocket.client.host, websocket.client.port) if websocket.client else "unknown"
        logger.debug("Realtime[dashboard->backend]: connection attempt from %s", peer)
        await websocket.accept()
        client = _Client(websocket, next(self._ids))
        # Register BEFORE building the snapshot so no event is missed in between.
        self._clients.add(client)
        logger.info("Realtime[dashboard->backend]: client %s connected from %s (%d connected)", client.id, peer, len(self._clients))
        sender = None
        end_reason = "disconnected"
        try:
            await self._send(client, await self.build_snapshot())
            sender = asyncio.create_task(self._sender(client))
            # If the sender dies (send timeout, broken socket) close the socket so the
            # receive loop below ends instead of waiting for a client that is gone.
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
                    client.queue.put_nowait(self.envelope("pong", {"client_time": request.get("t")}))
                elif kind == "snapshot_request":
                    client.queue.put_nowait(await self.build_snapshot())
        except WebSocketDisconnect as exc:
            end_reason = "disconnected (code %s)" % exc.code
        except (asyncio.CancelledError, asyncio.TimeoutError, asyncio.QueueFull):
            end_reason = "dropped (too slow or timed out)"
        except Exception:
            end_reason = "error"
            logger.warning("Realtime[dashboard->backend]: client %s ended with an unexpected error", client.id, exc_info=True)
        finally:
            logger.info("Realtime[dashboard->backend]: client %s %s (%d connected)", client.id, end_reason,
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


def create_realtime_router(hub):
    router = APIRouter()
    logger.info("Realtime[dashboard->backend]: WebSocket endpoint registered at /ws")

    @router.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        await hub.serve(websocket)

    return router

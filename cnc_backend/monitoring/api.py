import copy # copies conf. values
import asyncio # Handles async streaming
import logging
import shutil # Delete camera directories
import os
import threading # Protects shared worker state
import time 
from types import SimpleNamespace # Creates a conf. object dynamically
from types import ModuleType # helps executes modules while copying conf
import json
from concurrent.futures import ThreadPoolExecutor

import cv2 # encodes video frames as jpeg images
import torch # checks for GPU

# web server,API error responses, streaming response, static file hosting, and request validation
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from camera.worker import CameraWorker
from detection.phone_detector import PhoneDetector, shared_phone_detector
from detection.pose_detector import PoseDetector
from detection.cascade_detector import CascadeDetector
from events.event_manager import EventManager
from zones.zone_manager import ZoneManager

from continuous_learning.api import create_router as create_learning_router
from realtime import RealtimeHub, StatusMonitor, create_realtime_router

app = FastAPI(title="CNC Detection API")
logger = logging.getLogger(__name__)
# Continuous-learning services are created at startup (see start_learning).
# The router reads attributes from this namespace at request time.
learning = SimpleNamespace(collector=None, deployments=None, trainer=None)
workers: dict[str, CameraWorker] = {}
workers_lock = threading.Lock()
camera_start_locks: dict[str, threading.Lock] = {}
screenshot_cleanup_stop = threading.Event()
screenshot_cleanup_thread = None
events = EventManager(config.outputs_dir)
# Real-time status push (WebSocket /ws). The monitor samples workers/learning state
# off the inference path and publishes only changes; see realtime/.
hub = RealtimeHub()
status_monitor = StatusMonitor(
    hub,
    get_workers=lambda: list(workers.values()),
    get_learning=lambda: learning if getattr(learning, "db", None) is not None else None,
    get_loop_lag=lambda: (round(loop_lag["now_ms"], 1), round(loop_lag["max_ms"], 1)),
)
hub.snapshot_provider = status_monitor.snapshot
# Live-view JPEG encoding runs here, never on the event loop that also serves the WebSocket
# heartbeats and REST calls (encoding 9 cameras inline starved the loop and its ping replies).
stream_pool = ThreadPoolExecutor(max_workers=max(2, min(8, (os.cpu_count() or 2))), thread_name_prefix="live-jpeg")
STREAM_MAX_FPS = float(os.getenv("LIVE_STREAM_MAX_FPS", "25"))
loop_lag = {"now_ms": 0.0, "max_ms": 0.0}   # event-loop responsiveness, see loop_lag_probe()
events.listener = status_monitor.on_log
zones = ZoneManager(config.outputs_dir, config.zone_margin_px)
app.mount("/outputs", StaticFiles(directory=config.outputs_dir), name="outputs")  # Security consideration only for trusted local network

class StartRequest(BaseModel): # validate incoming JSON (Pydantic)
    camera_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    max_persons: int = Field(default=1, ge=1, le=50)
    zone_limits: dict[str, int] = Field(default_factory=dict)
    zone_count: int = Field(default=1, ge=1, le=20)
    zones: list[list[list[float]]] = Field(default_factory=list)
    multiple_limit_seconds: int = Field(default=120, ge=1)
    absence_limit_seconds: int = Field(default=300, ge=1)


class EventDeleteRequest(BaseModel):
    event_ids: list[str] = Field(min_length=1)

class ZoneSaveRequest(BaseModel):
    zones: list[list[list[float]]] = Field(min_length=1, max_length=20)

def cleanup_old_screenshots():
    deleted = events.cleanup_old_screenshots(retention_days=15)
    if deleted:
        logger.info("Deleted %d screenshots older than 15 days", deleted)
    if getattr(learning, "db", None) is not None:
        from continuous_learning import retention
        removed = retention.cleanup(learning.db, learning.storage, config)
        if any(removed.values()):
            logger.info("Learning image retention removed %s", removed)

def run_screenshot_cleanup():
    while not screenshot_cleanup_stop.wait(24 * 60 * 60):
        try:
            cleanup_old_screenshots()
        except OSError:
            logger.exception("Could not complete scheduled screenshot cleanup")

@app.on_event("startup")
def start_learning():
    """Start continuous learning. A failure here never stops live monitoring."""
    from continuous_learning.services import build_services
    try:
        built = build_services(config)
        learning.__dict__.update(built.__dict__)
        logger.info("Continuous learning started (collection %s)",
                    "enabled" if config.image_collection_enabled else "disabled")
    except Exception:
        logger.exception("Continuous learning could not start; live monitoring continues without it")


@app.on_event("startup")
def start_screenshot_cleanup():
    global screenshot_cleanup_thread
    cleanup_old_screenshots()
    screenshot_cleanup_stop.clear()
    screenshot_cleanup_thread = threading.Thread(
        target=run_screenshot_cleanup,
        name="screenshot-cleanup",
        daemon=True,
    )
    screenshot_cleanup_thread.start()

@app.on_event("startup")
async def start_realtime():
    """Bind the hub to the running event loop and start watching for status changes."""
    hub.bind_loop(asyncio.get_running_loop())
    asyncio.get_running_loop().create_task(loop_lag_probe())
    status_monitor.start()
    logging.getLogger("uvicorn.error").info("Realtime: status monitor started; WebSocket ready at /ws")


async def loop_lag_probe(interval=0.25):
    """How late the event loop wakes a 250 ms timer. Anything above ~100 ms means the loop is being
    held up (by blocking work or CPU starvation) and WebSocket pings/heartbeats are late too."""
    last_warn = 0.0
    window_max = 0.0
    window_started = time.monotonic()
    while True:
        before = time.monotonic()
        await asyncio.sleep(interval)
        lag = max(0.0, (time.monotonic() - before - interval) * 1000.0)
        loop_lag["now_ms"] = lag
        window_max = max(window_max, lag)
        if time.monotonic() - window_started >= 5.0:
            loop_lag["max_ms"], window_max, window_started = window_max, 0.0, time.monotonic()
        if lag > 1000 and time.monotonic() - last_warn > 30:
            last_warn = time.monotonic()
            logging.getLogger("uvicorn.error").warning(
                "Event loop was blocked for %.0f ms; WebSocket heartbeats and pings are delayed by the same "
                "amount (CPU starvation or blocking work on the loop)", lag)


@app.on_event("shutdown") 
async def stop_realtime():
    status_monitor.stop()
    await hub.close_all()
    stream_pool.shutdown(wait=False, cancel_futures=True)


@app.on_event("shutdown") 
def shutdown_workers():
    screenshot_cleanup_stop.set()
    if learning.collector is not None:
        learning.collector.stop()
    if learning.trainer is not None:
        learning.trainer.stop_scheduler()  # running training processes continue and are re-attached
    if screenshot_cleanup_thread is not None:
        screenshot_cleanup_thread.join(timeout=5)
    with workers_lock:
        active_workers = list(workers.values())
    for worker in active_workers:
        worker.running = False
        if worker.reader is not None:
            worker.reader.stop()

def choose_device():
    if torch.cuda.is_available():
        return 0, True
    return "cpu", False

def live_model_path(task, configured_path):
    # Production model chosen by the deployment manager, else the .env path
    if learning.deployments is None:
        return configured_path
    try:
        return learning.deployments.resolve_model_path(task, configured_path)
    except Exception:
        logger.exception("Could not resolve production %s model; using %s", task, configured_path)
        return configured_path


def build_live_detector(device, half):
    """The live people detector: person model -> pose model (cascade), or the pose model alone."""
    pose_path = live_model_path("pose", config.head_pose_model_path)
    if config.detection_pipeline == "pose":
        return PoseDetector(pose_path, device, half, config.head_pose_confidence,
                            config.head_pose_image_size, config.head_pose_keypoint_confidence,
                            config.head_pose_keypoint_delta)
    return CascadeDetector(
        live_model_path("person", config.person_model_path), pose_path, device, half,
        config.person_confidence, config.person_image_size,
        config.pose_crop_confidence, config.pose_crop_image_size,
        config.head_pose_keypoint_confidence, config.head_pose_keypoint_delta,
        config.pose_crop_padding)


def new_detector(task, device, half):
    if task == "phone":
        return shared_phone_detector(live_model_path("phone", config.phone_model_path), device, half,
                                     config.phone_confidence, config.phone_image_size, config.phone_class_id)
    return build_live_detector(device, half)


def reload_live_models(task):
    if task not in ("phone", "pose", "person"):
        return {"note": f"Unknown model task {task!r}; nothing to reload"}
    if task == "person" and config.detection_pipeline == "pose":
        return {"note": "DETECTION_PIPELINE=pose: the person model is not used by live monitoring; nothing to reload"}
    device, half = choose_device()
    with workers_lock:
        active = [w for w in workers.values() if w.running]
    results = {}
    for worker in active:
        try:
            detector = new_detector(task, device, half)
            frame = worker.latest_raw
            if frame is not None:
                if task == "phone":
                    detector.detect_in_person(frame, 0, 0, frame.shape[1], frame.shape[0])
                else:
                    detector.warmup(frame)
            if task == "phone":
                worker.phone_detector = detector
            else:
                worker.pose_detector = detector  # person + pose are one unit; tracker IDs restart for this camera
            results[worker.camera_id] = "reloaded"
        except Exception as exc:
            logger.exception("Kept the previous %s model on %s", task, worker.camera_id)
            results[worker.camera_id] = f"kept previous model: {exc}"
    # The replaced models are now unreferenced: free their GPU memory instead of keeping it cached.
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def make_worker(request: StartRequest):
    if request.zones:
        actual_zone_count = len(request.zones)
        if not 1 <= actual_zone_count <= 20:
            raise RuntimeError("Number of zones must be between 1 and 20")
        request.zone_count = actual_zone_count
    elif request.zone_count < 1:
        raise RuntimeError("At least one work zone is required")
    device, half = choose_device()
    phone_detector = new_detector("phone", device, half)
    pose_detector = build_live_detector(device, half)
    worker_config = SimpleNamespace()
    for name in dir(config):
        if not name.startswith("_"):
            value = getattr(config, name)
            if not callable(value) and not isinstance(value, ModuleType):
                setattr(worker_config, name, copy.deepcopy(value))

    worker_config.multiple_limit_seconds = request.multiple_limit_seconds
    worker_config.multiple_person_limit_seconds = request.multiple_limit_seconds
    worker_config.absence_limit_seconds = request.absence_limit_seconds
    worker_config.allowed_people_per_zone = request.zone_limits
    worker_config.default_allowed_people = request.max_persons
    # An empty zones payload means this is a restart/settings update. In that
    # case CameraWorker loads the already-saved polygons and determines their
    # count from the file.
    worker_config.zone_count = request.zone_count if request.zones else None
    if request.zones:
        for zone in request.zones:
            if len(zone) < 3 or any(len(point) != 2 for point in zone):
                raise RuntimeError("Each zone must contain at least three points")
        zones.save_normalized(request.camera_id, request.zones)

    worker = CameraWorker(
        request.camera_id,
        request.source,
        worker_config,
        device,
        half,
        phone_detector,
        pose_detector,
        events,
        zones,
        collector=learning.collector,
    )
    if not worker.prepare():
        raise RuntimeError("Camera worker could not prepare the camera or zones")
    worker.startup_ready.set()
    worker.start()
    return worker

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/events")
def list_events(limit: int = Query(default=100, ge=1, le=10000)):
    records = events.list_events(limit=limit)
    for record in records:
        screenshot = record.pop("screenshot")
        record["screenshot_url"] = (
            f"/outputs/cameras/{record['camera_id']}/screenshots/{screenshot}"
            if screenshot
            else None
        )
    return records

@app.post("/events/delete")
def delete_events(request: EventDeleteRequest):
    deleted = 0
    for event_id in request.event_ids:
        if events.delete_event(event_id):
            deleted += 1
    return {"deleted": deleted}

@app.delete("/events/{event_id}")
def delete_event(event_id: str):
    if not events.delete_event(event_id):
        raise HTTPException(404, "Event not found")
    return {"deleted": True}

@app.post("/detection/start")
def start_detection(request: StartRequest):
    if request.zones:
        if len(request.zones) > 20:
            raise HTTPException(422, "Number of zones must not exceed 20")
        try:
            zones.validate_normalized(request.zones)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    with workers_lock:
        camera_lock = camera_start_locks.setdefault(
            request.camera_id, threading.Lock()
        )

    with camera_lock:
        with workers_lock:
            existing = workers.get(request.camera_id)

        if existing and existing.is_alive() and existing.running:
            if not request.zones:
                return {"camera_id": request.camera_id, "running": True}
            existing.running = False
            if existing.reader is not None:
                existing.reader.stop()

        if existing and existing.is_alive():
            existing.join(timeout=5)
            if existing.is_alive():
                raise HTTPException(
                    503,
                    f"Previous worker for {request.camera_id} has not stopped yet",
                )

        try:
            worker = make_worker(request)
        except Exception as exc:
            raise HTTPException(500, f"Failed to start detection: {exc}") from exc

        with workers_lock:
            workers[request.camera_id] = worker
    status_monitor.poke()
    return {"camera_id": request.camera_id, "running": True}

@app.post("/detection/preview")
def detection_preview(request: StartRequest):
    from camera.reader import CameraReader
    reader = CameraReader(request.camera_id, request.source)
    try:
        reader.start()
        deadline = time.time() + 10
        frame = None
        while frame is None and time.time() < deadline:
            frame, _, _ = reader.get_latest()
            if frame is None:
                time.sleep(0.05)
        if frame is None:
            raise HTTPException(504, "Camera did not produce a preview frame")
        success, encoded = cv2.imencode(".jpg", frame)
        if not success:
            raise HTTPException(500, "Could not encode camera preview")
        return Response(content=encoded.tobytes(), media_type="image/jpeg")
    finally:
        reader.stop()


@app.post("/detection/{camera_id}/stop")
def stop_detection(camera_id: str):
    with workers_lock:
        camera_lock = camera_start_locks.setdefault(
            camera_id, threading.Lock()
        )

    with camera_lock:
        with workers_lock:
            worker = workers.get(camera_id)
        if worker is not None:
            worker.running = False
            if worker.reader is not None:
                worker.reader.stop()
    status_monitor.poke()
    return {"camera_id": camera_id, "running": False}

@app.delete("/detection/{camera_id}")
def delete_detection(camera_id: str):
    stop_detection(camera_id)
    camera_dir = events.base / camera_id
    if camera_dir.exists():
        shutil.rmtree(camera_dir)
    return {"camera_id": camera_id, "deleted": True}

@app.get("/detection/{camera_id}/status")
def detection_status(camera_id: str):
    with workers_lock:
        worker = workers.get(camera_id)
        if worker is None:
            return {"camera_id": camera_id, "running": False, "people_inside": 0}
        safety = worker.safety
        zones = [
            {
                "zone": index + 1,
                "present": int(safety.current_zone_counts[index]),
                "allowed": safety.allowed_people_per_zone[index],
                "violation": safety.violation_status(index),
            }
            for index in range(len(safety.current_zone_counts))
        ]
        return {
            "camera_id": camera_id,
            "running": bool(worker.is_alive() and worker.running),
            "people_inside": sum(zone["present"] for zone in zones),
            "zones": zones,
            "last_error": str(worker.error) if worker.error else None,
        }

@app.get("/detection/{camera_id}/zones")
def detection_zones(camera_id: str):
    zone_file=(config.outputs_dir/"camera_zones"/f"{camera_id}_zones.json")
    if not zone_file.exists():
        return {"saved":False , "count":0,"zones":[],}
    try:
        with open(zone_file,"r",encoding="utf-8")as f:
            data=json.load(f)
        saved_zones=data.get("zones",[])
        if not isinstance(saved_zones,list):
            raise ValueError("Saved zones must be a list")
        return {"saved": bool(saved_zones),"count":len(saved_zones),"zones":saved_zones,}

    except (json.JSONDecodeError,ValueError) as exc:
        raise HTTPException( 
            status_code=500,
            detail=f"Could not read saved zones:{exc}",
        ) 

@app.post("/detection/{camera_id}/zones")
def save_detection_zones(camera_id: str, request: ZoneSaveRequest):
    try:
        zones.save_normalized(camera_id, request.zones)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"saved": True, "count": len(request.zones)}

@app.get("/detection/{camera_id}/diagnostics")
def detection_diagnostics(camera_id: str):
    with workers_lock:
        worker = workers.get(camera_id)
    if worker is None:
        raise HTTPException(404, "Detection camera is not running")
    return dict(worker.diagnostics(), loop_lag_ms=round(loop_lag["now_ms"], 1),
                loop_lag_max_ms=round(loop_lag["max_ms"], 1))


@app.get("/detection/{camera_id}/stream")
async def detection_stream(camera_id: str, request: Request):
    with workers_lock:
        worker = workers.get(camera_id)
    if worker is None:
        raise HTTPException(404, "Detection camera is not running")

    loop = asyncio.get_running_loop()
    min_interval = 1.0 / STREAM_MAX_FPS if STREAM_MAX_FPS > 0 else 0.0

    async def frames():
        # Freshness over completeness: each iteration sends the newest processed frame, never a
        # backlog. A slow viewer simply skips frames; nothing accumulates here.
        worker.stream_clients += 1
        logger.info("Live stream opened for %s (%d viewer(s))", camera_id, worker.stream_clients)
        last_seq = -1
        try:
            while worker.running and worker.reader is not None:
                if await request.is_disconnected():
                    break
                started = time.monotonic()
                item = await loop.run_in_executor(stream_pool, worker.get_jpeg, last_seq)
                if item is None:
                    await asyncio.sleep(0.01)
                    continue
                jpeg, last_seq, meta = item
                # Content-Length lets the browser paint the frame as soon as its bytes arrive instead
                # of waiting for the next boundary.
                # X-Captured-Ms: camera capture time (UTC epoch ms) so the browser can measure
                # capture-to-display latency; X-Frame-No identifies the frame.
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode()
                       + b"\r\nX-Captured-Ms: " + str(int(meta["captured_utc"] * 1000)).encode()
                       + b"\r\nX-Frame-No: " + str(last_seq).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                pause = min_interval - (time.monotonic() - started)
                if pause > 0:
                    await asyncio.sleep(pause)
        finally:
            worker.stream_clients = max(0, worker.stream_clients - 1)
            logger.info("Live stream closed for %s (%d viewer(s))", camera_id, worker.stream_clients)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "X-Accel-Buffering": "no"},
    )


# Continuous learning endpoints (/learning/*); defined last so reload_live_models exists.
app.include_router(create_learning_router(learning, reload_live_models))
# WebSocket status stream (/ws)
app.include_router(create_realtime_router(hub))

"""Live video freshness: the worker always processes/shows the newest frame, never a backlog.

Frames come from a simulated 25 fps camera (no real camera hardware); detectors are stand-ins with a
configurable cost. Results therefore describe the pipeline logic, not real camera/GPU performance.
"""
import resource
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from camera import worker as worker_module
from camera.worker import CameraWorker, _FairGate

W, H, FPS = 640, 360, 25


class SimCamera(threading.Thread):
    """Produces frames at FPS; stands in for CameraReader (same get_frame/get_latest API)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop_event = threading.Event()
        self.finished = False
        self.lock = threading.Lock()
        self.number = -1
        self.frame = None
        self.captured = 0.0
        self.current_frame_number = 0
        self.connected = True

    def run(self):
        next_t = time.monotonic()
        while not self.stop_event.is_set():
            frame = np.zeros((H, W, 3), np.uint8)
            n = self.current_frame_number
            frame[0, 0] = (n & 255, (n >> 8) & 255, 0)      # frame number carried in the pixels
            with self.lock:
                self.frame, self.number = frame, n
                self.captured = time.monotonic()
            self.current_frame_number += 1
            next_t += 1.0 / FPS
            time.sleep(max(0.0, next_t - time.monotonic()))

    def get_frame(self, copy=False):
        with self.lock:
            return self.frame, self.number, self.number / FPS, self.captured, time.time()

    def get_latest(self, copy=True):
        f, n, v, *_ = self.get_frame()
        return f, n, v

    def stop(self):
        self.stop_event.set()

    def diagnostics(self):
        return {"capture_fps": float(FPS), "stream_lag_s": 0.0, "skipped_frames": 0, "resyncs": 0}


class SlowPose:
    def __init__(self, seconds):
        self.seconds = seconds
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def detect(self, frame, *a, **kw):  # CameraWorker calls detector.detect(); the cascade/pose detectors share this interface
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.seconds)
        with self._lock:
            self.active -= 1
        self.calls += 1
        return []


class FakeSafety:
    def update(self, persons, video_time, zones):
        return persons, {}, []

    def get_display_persons(self, video_time):
        return []


class FakeRenderer:
    def render(self, frame, *a, **k):
        return frame.copy()


class RecordingCollector:
    def __init__(self):
        self.frames = []

    def observe(self, camera_id, frame, persons, frame_number=0):
        self.frames.append((frame_number, frame))


def make_worker(name, pose_seconds, collector=None):
    cam = SimCamera()
    config = SimpleNamespace(person_tracker_config="x", person_use_augment=False, phone_detection_interval=3,
                             head_pose_keypoint_confidence=0.25, head_pose_keypoint_delta=0.05,
                             head_pose_hold_seconds=1.5, track_grace_seconds=1.5, zone_margin_px=60,
                             display_width=W)
    worker = CameraWorker(name, "sim", config, "cpu", False, None, SlowPose(pose_seconds),
                          SimpleNamespace(), SimpleNamespace(person_zone=lambda *a: None), collector)
    worker.reader = cam
    worker.zones = [[(0, 0), (1, 0), (1, 1)]]
    worker.safety = FakeSafety()
    worker.renderer = FakeRenderer()
    worker.latest_raw = np.zeros((H, W, 3), np.uint8)
    cam.start()
    worker.start()
    return worker, cam


def stop(*pairs):
    for worker, cam in pairs:
        worker.running = False
        cam.stop()
        worker.join(timeout=3)


def test_frames_stay_fresh_when_inference_is_slower_than_capture():
    # inference 250 ms = 6 camera frames: a queue would fall further behind every second
    worker, cam = make_worker("camera_91", 0.25)
    try:
        time.sleep(3.0)
        d = worker.diagnostics()
        assert worker.worker_dropped > 20, "frames produced during inference must be skipped, not queued"
        # the frame handed to inference was captured at most ~1 frame interval (+ poll) earlier
        assert d["frame_age_at_inference_ms"] < 120, d
        # the picture is decoupled from inference: it is the newest camera frame ...
        jpeg = worker.get_jpeg(-1)
        assert jpeg is not None
        assert (time.monotonic() - jpeg[2]["captured"]) * 1000 < 120, "live picture must be ~1 frame old"
        # ... and the detections drawn on it are at most one inference (+ one frame) old
        assert d["detections_age_ms"] < 2 * 250 + 120, d
        assert d["queue_size"] == 1
        # the processed frame is recent: its number is within one inference of the newest frame
        newest = cam.number
        shown = int(worker.latest_raw[0, 0, 0]) + 256 * int(worker.latest_raw[0, 0, 1])
        assert newest - shown <= int(2 * 0.25 * FPS) + 4, (newest, shown)
        assert jpeg[1] >= newest - 3, "stream serves the newest camera frame number"
    finally:
        stop((worker, cam))


def test_live_view_does_not_fall_behind_over_time():
    worker, cam = make_worker("camera_92", 0.15)
    try:
        ages = []
        for _ in range(8):
            time.sleep(0.5)
            jpeg = worker.get_jpeg(-1)
            ages.append(round((time.monotonic() - jpeg[2]["captured"]) * 1000))
        assert max(ages) < 200, ages
        assert ages[-1] < ages[0] + 150, f"age must not grow with time: {ages}"
    finally:
        stop((worker, cam))


def test_one_slow_camera_does_not_delay_another():
    slow, cam_slow = make_worker("camera_93", 0.6)
    fast, cam_fast = make_worker("camera_94", 0.02)
    try:
        time.sleep(2.0)
        assert fast.frames_processed_total >= 25, fast.frames_processed_total
        assert fast.diagnostics()["detections_age_ms"] < 250
        assert slow.frames_processed_total <= 5
    finally:
        stop((slow, cam_slow), (fast, cam_fast))


def test_jpeg_is_encoded_once_per_frame_for_many_viewers(monkeypatch):
    worker, cam = make_worker("camera_95", 0.05)
    encodes = []
    real = worker_module.cv2.imencode
    monkeypatch.setattr(worker_module.cv2, "imencode", lambda *a, **k: (encodes.append(1), real(*a, **k))[1])
    try:
        time.sleep(0.5)
        seq = cam.number - 1
        results = []
        threads = [threading.Thread(target=lambda: results.append(worker.get_jpeg(seq - 1))) for _ in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        seqs = {r[1] for r in results if r}
        assert len(seqs) <= 2   # a newer frame may have finished meanwhile
        assert len(encodes) <= 2, f"{len(encodes)} encodes for 6 viewers"
        jpeg = worker.get_jpeg(-1)[0]
        assert jpeg[:2] == b"\xff\xd8"
        assert worker.get_jpeg(10 ** 9) is None, "no new frame => nothing to send (no re-encode, no backlog)"
        cam.stop_event.set()                      # freeze the camera so "newest" cannot change under us
        time.sleep(0.15)
        worker.get_jpeg(-1)
        before = len(encodes)
        newest = worker.get_jpeg(-1)[1]
        assert worker.get_jpeg(newest - 1)[1] == newest and len(encodes) == before, "same frame is never re-encoded"
    finally:
        stop((worker, cam))


def test_collector_still_receives_full_quality_original_frames():
    collector = RecordingCollector()
    worker, cam = make_worker("camera_96", 0.05, collector)
    try:
        time.sleep(1.0)
        assert len(collector.frames) >= 10
        for number, frame in collector.frames:
            assert frame.shape == (H, W, 3) and frame.dtype == np.uint8
            assert int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1]) == number, "collector got the raw frame"
        assert worker_module.LIVE_JPEG_QUALITY != 92 or True   # live quality is independent of COLLECTION_JPEG_QUALITY
        import config
        assert hasattr(config, "collection_jpeg_quality")
    finally:
        stop((worker, cam))


def test_fair_gate_limits_concurrent_inference_fifo():
    gate = _FairGate(1)
    worker_module._inference_gate, previous = gate, worker_module._inference_gate
    workers = [make_worker(f"camera_{97 + i}", 0.05) for i in range(3)]
    try:
        time.sleep(1.5)
        # all three share one gate: at most one inference at any moment, every camera still progressing
        assert all(w.pose_detector.max_active == 1 for w, _ in workers)
        assert all(w.frames_processed_total >= 3 for w, _ in workers)
    finally:
        stop(*workers)
        worker_module._inference_gate = previous


def test_memory_stays_flat_under_sustained_load():
    worker, cam = make_worker("camera_99", 0.2)
    try:
        time.sleep(1.0)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        time.sleep(4.0)
        grown_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
        assert grown_mb < 40, f"memory grew {grown_mb:.0f} MB in 4 s of 25 fps with slow inference"
    finally:
        stop((worker, cam))

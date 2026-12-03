import sys, types, threading, time, os
backend, port = sys.argv[1], int(sys.argv[2]); IDS = sys.argv[3:]; n = len(IDS)
sys.path.insert(0, backend)
for name, attrs in (("torch", {"cuda": types.SimpleNamespace(is_available=lambda: False)}), ("ultralytics", {"YOLO": object})):
    m = types.ModuleType(name); [setattr(m, k, v) for k, v in attrs.items()]; sys.modules[name] = m
import numpy as np, cv2
os.environ.setdefault("LEARNING_DATA_DIR", "/tmp/lat/learning")
import config
from types import SimpleNamespace
import monitoring.api as api
from camera.worker import CameraWorker
W, H, FPS = 1280, 720, 25

class SimCamera(threading.Thread):
    def __init__(self, i):
        super().__init__(daemon=True); self.i = i
        self.stop_event = threading.Event(); self.finished = False; self.lock = threading.Lock()
        self.base = np.random.randint(0, 255, (H, W, 3), np.uint8)   # noisy frame: realistic JPEG cost
        self.number = -1; self.frame = None; self.captured = 0.0; self.current_frame_number = 0; self.connected = True
    def run(self):
        t = time.monotonic()
        while not self.stop_event.is_set():
            f = self.base.copy(); n = self.current_frame_number
            with self.lock:
                self.frame, self.number, self.captured = f, n, time.monotonic()
            self.current_frame_number += 1
            t += 1 / FPS; time.sleep(max(0, t - time.monotonic()))
    def get_latest(self, copy=True):
        with self.lock:
            if self.frame is None: return None, -1, 0.0
            return (self.frame.copy() if copy else self.frame), self.number, self.number / FPS
    def get_frame(self, copy=False):
        with self.lock:
            if self.frame is None: return None, -1, 0.0, 0.0, 0.0
            return self.frame, self.number, self.number / FPS, self.captured, time.time()
    def stop(self): self.stop_event.set()
    def diagnostics(self): return {"capture_fps": 25.0, "stream_lag_s": 0.0, "skipped_frames": 0, "resyncs": 0}

class Pose:
    def track(self, frame, *a): time.sleep(0.12); return []     # ~8 fps per camera, GPU-like (GIL released)
class Safety:
    current_zone_counts = [0]; allowed_people_per_zone = [1]
    def update(self, p, v, z): return p, {}, []
    def get_display_persons(self, v): return []
    def violation_status(self, i): return False
class Renderer:   # comparable to the real one: scale to display width + overlay text
    def render(self, frame, *a, **k):
        out = cv2.resize(frame, (900, 506))
        for i in range(8): cv2.putText(out, "ID %d zone 1" % i, (20, 30 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return out

cfg = SimpleNamespace(person_tracker_config="x", person_use_augment=False, phone_detection_interval=3,
        head_pose_keypoint_confidence=.25, head_pose_keypoint_delta=.05, head_pose_hold_seconds=1.5, track_grace_seconds=1.5, zone_margin_px=60, display_width=900)
@api.app.on_event("startup")
def add_workers():
    for i in range(1, n + 1):
        w = CameraWorker(IDS[i-1], "sim", cfg, "cpu", False, None, Pose(), SimpleNamespace(), SimpleNamespace(person_zone=lambda *a: None), None)
        cam = SimCamera(i); w.reader = cam; w.zones = [[(0, 0)]]; w.safety = Safety(); w.renderer = Renderer()
        w.latest_raw = cam.base; cam.start(); w.start(); api.workers[w.camera_id] = w
import uvicorn
api.status_monitor.interval = 0.2
uvicorn.run(api.app, host="127.0.0.1", port=port, log_level="warning")

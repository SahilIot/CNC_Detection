# image collector moduler -> responsible for automatically collect useful images from live cctv save them for future fine tune
import json
import logging
import queue
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import image_filter
from .db import row_dict, utc_now
from .duplicate_detector import DuplicateDetector, dhash
from .pre_annotator import from_live_predictions

logger = logging.getLogger(__name__)

CAMERA_SETTINGS_REFRESH_SECONDS = 30
STORAGE_REFRESH_SECONDS = 60


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)

# group images collected from the same camera during same time period
def session_key(camera_id, captured, block_hours):
    block_hours = max(1, int(block_hours))
    return f"{camera_id}|{captured:%Y-%m-%d}|{captured.hour // block_hours:02d}"

# IMP -> maintains a small amount of history for each camera
class UncertaintySignals:
    # Per-camera state for signals that need history (lighting, track churn)

    def __init__(self):
        self.brightness_ema = None
        self.previous_ids = set()
        self.recent_churn = deque(maxlen=30)

    def evaluate(self, frame, persons, cfg, frame_number):
        triggers = []
        h, w = frame.shape[:2]
        person_conf = cfg.person_confidence
        phone_conf = cfg.phone_confidence
        boxes = []
        for person in persons:
            box = (person["x1"], person["y1"], person["x2"], person["y2"])
            boxes.append(box)
            conf = person.get("confidence")
            if conf is not None and conf < person_conf + cfg.uncertain_person_band:
                triggers.append("low_person_confidence")
            for phone in person.get("phone_boxes") or []:
                pc = phone.get("confidence")
                if pc is not None and pc < phone_conf + cfg.uncertain_phone_band:
                    triggers.append("uncertain_phone")
            keypoints = person.get("pose_keypoints") or []
            if not keypoints and person.get("zone") is not None:
                # The person model found them but the pose stage did not: exactly the image the pose model
                # needs to learn from.
                triggers.append("unreliable_pose")
            if keypoints:
                head = [kp[2] for kp in keypoints[:5]]
                body = [kp[2] for kp in keypoints]
                if (person.get("zone") is not None and head
                        and float(np.mean(body)) < cfg.uncertain_keypoint_mean):
                    triggers.append("unreliable_pose")
            # Box clipped by the frame edge: person only partly visible.
            margin = 3
            if box[0] <= margin or box[1] <= margin or box[2] >= w - margin or box[3] >= h - margin:
                triggers.append("partially_visible")
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bh > 0 and bw / bh > 1.3:
                triggers.append("unusual_box_shape")  # crouching, lying or merged detections
            if person.get("id", 0) < 0:
                triggers.append("tracking_inconsistent")  # tracker has not assigned an ID
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if iou(boxes[i], boxes[j]) >= cfg.occlusion_iou_threshold:
                    triggers.append("occlusion")
        # Track churn: IDs appearing while others vanish suggests ID switches.
        ids = {p.get("id") for p in persons if p.get("id") is not None and p.get("id") >= 0}
        appeared = len(ids - self.previous_ids)
        vanished = len(self.previous_ids - ids)
        self.recent_churn.append(min(appeared, vanished))
        if sum(self.recent_churn) >= cfg.track_churn_threshold and appeared and vanished:
            triggers.append("tracking_inconsistent")
            self.recent_churn.clear()
        self.previous_ids = ids
        # Lighting change, sampled every 5 frames on a tiny grey copy.
        if frame_number % 5 == 0:
            small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)
            brightness = float(small.mean())
            if self.brightness_ema is not None and abs(brightness - self.brightness_ema) >= cfg.lighting_change_threshold:
                triggers.append("lighting_change")
                self.brightness_ema = brightness
            elif self.brightness_ema is None:
                self.brightness_ema = brightness
            else:
                self.brightness_ema = 0.9 * self.brightness_ema + 0.1 * brightness
        return sorted(set(triggers))

# Main class -> manages the complete collection process
class Collector:
    def __init__(self, db, cfg, storage_dir, model_versions=None, clock=time.time):
        self.db = db
        self.cfg = cfg
        self.storage_dir = Path(storage_dir)
        self.images_dir = self.storage_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.model_versions = model_versions or {}
        self.clock = clock
        self.duplicates = DuplicateDetector(cfg.duplicate_hash_distance, cfg.duplicate_history_size)
        self.queue = queue.Queue(maxsize=max(1, cfg.collection_queue_size))
        self._lock = threading.Lock()
        self._last_routine = {}
        self._last_uncertain = {}
        self._hourly = defaultdict(deque)
        self._signals = defaultdict(UncertaintySignals)
        self._seeded = set()
        self._camera_settings = {}
        self._camera_settings_at = 0.0
        self._storage_bytes = None
        self._storage_at = 0.0
        self.stats = defaultdict(lambda: defaultdict(int))
        self._stop = threading.Event()
        self._thread = None

    #  lifecycle 
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._writer_loop, name="learning-collector", daemon=True)
        self._thread.start()

    def stop(self, timeout=5):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    @property
    def enabled(self):
        return bool(self.cfg.image_collection_enabled)

    # camera settings 
    def camera_settings(self, camera_id):
        now = self.clock()
        if now - self._camera_settings_at > CAMERA_SETTINGS_REFRESH_SECONDS:
            try:
                with self.db.connect() as conn:
                    rows = conn.execute("SELECT * FROM camera_settings").fetchall()
                self._camera_settings = {r["camera_id"]: dict(r) for r in rows}
            except Exception:
                logger.exception("Could not read camera collection settings")
            self._camera_settings_at = now
        return self._camera_settings.get(camera_id, {})

    def invalidate_camera_settings(self):
        self._camera_settings_at = 0.0

    def storage_bytes(self):
        now = self.clock()
        if self._storage_bytes is None or now - self._storage_at > STORAGE_REFRESH_SECONDS:
            with self.db.connect() as conn:
                row = conn.execute("SELECT COALESCE(SUM(size_bytes), 0) AS total FROM images").fetchone()
            self._storage_bytes = int(row["total"])
            self._storage_at = now
        return self._storage_bytes

    # hot path 
    def observe(self, camera_id, frame, persons, frame_number=0):
        # Decide whether to keep this frame. Never raises, never blocks
        if not self.enabled or frame is None:
            return None
        try:
            return self._observe(camera_id, frame, persons, frame_number)
        except Exception:
            logger.exception("Collector.observe failed for %s", camera_id)
            return None

    def _observe(self, camera_id, frame, persons, frame_number):
        cfg = self.cfg
        settings = self.camera_settings(camera_id)
        if settings and not settings.get("collection_enabled", 1):
            return None
        now = self.clock()
        stats = self.stats[camera_id]
        triggers = []
        if cfg.uncertainty_collection_enabled:
            triggers = self._signals[camera_id].evaluate(frame, persons, cfg, frame_number)

        reason = None
        interval = settings.get("routine_interval") or cfg.routine_sample_interval
        if cfg.routine_sampling_enabled and now - self._last_routine.get(camera_id, -1e18) >= interval:
            reason = "routine"
        elif triggers and now - self._last_uncertain.get(camera_id, -1e18) >= cfg.uncertainty_min_interval:
            reason = "uncertain"
        if reason is None:
            return None

        hourly = self._hourly[camera_id]
        while hourly and now - hourly[0] > 3600:
            hourly.popleft()
        max_per_hour = settings.get("max_per_hour") or cfg.max_images_per_camera_per_hour
        if len(hourly) >= max_per_hour:
            stats["rate_limited"] += 1
            return None
        limit_bytes = cfg.max_learning_storage_gb * 1024 ** 3
        if limit_bytes > 0 and self.storage_bytes() >= limit_bytes:
            stats["storage_full"] += 1
            return None

        # Timers advance even if the frame is later filtered, so a camera
        # showing a static scene is not re-checked every frame.
        if reason == "routine":
            self._last_routine[camera_id] = now
        else:
            self._last_uncertain[camera_id] = now
        item = {
            "camera_id": camera_id,
            "frame": frame.copy(),
            "persons": [self._snapshot(p) for p in persons],
            "reason": reason,
            "triggers": triggers,
            "captured": datetime.fromtimestamp(now, timezone.utc),
        }
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            stats["dropped_queue_full"] += 1
            return None
        hourly.append(now)
        stats["queued"] += 1
        return reason

    @staticmethod
    def _snapshot(person):
        keep = ("id", "x1", "y1", "x2", "y2", "confidence", "zone", "head_down")
        snap = {k: person.get(k) for k in keep}
        snap["pose_keypoints"] = list(person.get("pose_keypoints") or [])
        snap["phone_boxes"] = [dict(b) for b in person.get("phone_boxes") or []]
        return snap

    #  background writer 
    def _writer_loop(self):
        while not self._stop.is_set():
            try:
                item = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.process(item)
            except Exception:
                logger.exception("Collector could not store a frame")
            finally:
                self.queue.task_done()

    def _seed_duplicates(self, camera_id):
        if camera_id in self._seeded:
            return
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT phash FROM images WHERE camera_id = ? ORDER BY id DESC LIMIT ?",
                (camera_id, self.cfg.duplicate_history_size),
            ).fetchall()
        self.duplicates.seed(camera_id, [r["phash"] for r in reversed(rows)])
        self._seeded.add(camera_id)

    def process(self, item):
        # Filter and store one queued frame. Returns the new image id or None.
        cfg = self.cfg
        camera_id = item["camera_id"]
        frame = item["frame"]
        stats = self.stats[camera_id]
        quality = image_filter.analyse(frame, cfg.blur_threshold, cfg.min_brightness, cfg.max_brightness, cfg.min_contrast )
        if not quality.ok:
            stats["skipped_quality"] += 1
            return None
        self._seed_duplicates(camera_id)
        frame_hash = dhash(frame)
        is_dup, _ = self.duplicates.check(camera_id, frame_hash)
        # Uncertain frames are only dropped as duplicates when they are
        # pixel-identical-ish (distance <= 2): small changes can matter there.
        if is_dup and (item["reason"] == "routine" or self._closest(camera_id, frame_hash) <= 2):
            stats["skipped_duplicate"] += 1
            return None

        captured = item["captured"]
        day_dir = self.images_dir / camera_id / f"{captured:%Y-%m-%d}"
        day_dir.mkdir(parents=True, exist_ok=True)
        name = f"{captured:%H%M%S}_{int(captured.microsecond / 1000):03d}_{item['reason']}_{frame_hash[:6]}.jpg"
        path = day_dir / name
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, cfg.collection_jpeg_quality])
        if not ok:
            stats["encode_failed"] += 1
            return None
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(encoded.tobytes())
        tmp.replace(path)
        size = path.stat().st_size
        rel = path.relative_to(self.storage_dir).as_posix()
        h, w = frame.shape[:2]
        suggestions = []
        if cfg.auto_annotation_enabled:
            suggestions = from_live_predictions(item["persons"], cfg.phone_class_id, cfg.head_pose_keypoint_confidence, self.model_versions)
        now = utc_now()
        try:
            with self.db.connect() as conn:
                cur = conn.execute(
                    """INSERT INTO images (camera_id, captured_at, session_key, path, width, height,
                           reason, triggers, phash, blur, brightness, contrast, lighting, size_bytes,
                           status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
                    (camera_id, captured.isoformat(timespec="milliseconds"),
                     session_key(camera_id, captured, cfg.split_session_hours), rel, w, h,
                     item["reason"], json.dumps(item["triggers"]), frame_hash,
                     quality.blur, quality.brightness, quality.contrast, quality.lighting, size, now),
                )
                image_id = cur.lastrowid
                for s in suggestions:
                    insert_annotation(conn, image_id, s, "model", now)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        self.duplicates.add(camera_id, frame_hash)
        if self._storage_bytes is not None:
            self._storage_bytes += size
        stats["stored"] += 1
        stats[f"stored_{item['reason']}"] += 1
        return image_id

    def _closest(self, camera_id, frame_hash):
        _, closest = self.duplicates.check(camera_id, frame_hash)
        return closest if closest is not None else 64

    def drain(self, timeout=10):
        # Process everything queued (used by tests and on shutdown).
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            try:
                self.process(item)
            finally:
                self.queue.task_done()
        # Wait for an item the writer thread may still be saving.
        while self.queue.unfinished_tasks and time.time() < deadline:
            time.sleep(0.01)

    def overview(self):
        with self.db.connect() as conn:
            totals = {r["status"]: r["n"] for r in conn.execute(
                "SELECT status, COUNT(*) AS n FROM images GROUP BY status")}
            today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            today = conn.execute( "SELECT COUNT(*) AS n FROM images WHERE captured_at LIKE ?", (today_prefix + "%",)).fetchone()["n"]
            per_camera = [row_dict(r) for r in conn.execute(
                """SELECT camera_id, COUNT(*) AS total,
                          SUM(status='pending') AS pending, SUM(status='approved') AS approved,
                          SUM(status='rejected') AS rejected, SUM(reason='routine') AS routine,
                          SUM(reason='uncertain') AS uncertain, SUM(size_bytes) AS bytes,
                          MAX(captured_at) AS last_captured
                   FROM images GROUP BY camera_id ORDER BY camera_id""")]
            triggers = defaultdict(int)
            for r in conn.execute("SELECT triggers FROM images WHERE reason = 'uncertain'"):
                for t in json.loads(r["triggers"] or "[]"):
                    triggers[t] += 1
        live = {cam: dict(s) for cam, s in self.stats.items()}
        for row in per_camera:
            row.update(self._camera_settings.get(row["camera_id"], {}))
        return {
            "enabled": self.enabled,
            "total": sum(totals.values()),
            "today": today,
            "pending": totals.get("pending", 0),
            "approved": totals.get("approved", 0),
            "rejected": totals.get("rejected", 0),
            "corrupt": totals.get("corrupt", 0),
            "storage_bytes": self.storage_bytes(),
            "storage_limit_bytes": int(self.cfg.max_learning_storage_gb * 1024 ** 3),
            "per_camera": per_camera,
            "uncertainty_triggers": dict(triggers),
            "session_stats": live,
            "queue_size": self.queue.qsize(),
        }


def insert_annotation(conn, image_id, suggestion, source, now):
    x1, y1, x2, y2 = suggestion["box"]
    conn.execute("""INSERT INTO annotations (image_id, task, class_id, x1, y1, x2, y2, confidence,
               keypoints, source, model_version, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (image_id, suggestion["task"], int(suggestion["class_id"]),
         float(min(x1, x2)), float(min(y1, y2)), float(max(x1, x2)), float(max(y1, y2)),
         suggestion.get("confidence"),
         json.dumps(suggestion["keypoints"]) if suggestion.get("keypoints") is not None else None,
         source, suggestion.get("model_version"), now, now),
    )

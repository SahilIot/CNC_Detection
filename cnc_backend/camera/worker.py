import os
import threading # Allows each camers worker to run independently
import time # Measures processing FPS and add small waits
import cv2 # draws bounding boxes and event annotations

from zones.zone_manager import ZoneManager
from safety.rules import SafetyRules
from display.renderer import Renderer

# Live-view JPEG quality (the continuous-learning collector has its own COLLECTION_JPEG_QUALITY).
LIVE_JPEG_QUALITY = int(os.getenv("LIVE_JPEG_QUALITY", "80"))


class _FairGate:
    """FIFO limit on how many cameras run inference at once (INFERENCE_CONCURRENCY, 0 = unlimited).

    Optional: with many cameras on one GPU/CPU, unlimited parallel inference oversubscribes the
    device and starves capture and web threads; a small limit keeps every camera at its newest frame."""

    def __init__(self, limit):
        self.limit = limit
        self._cond = threading.Condition()
        self._active = 0
        self._queue = []

    def __enter__(self):
        if self.limit <= 0:
            return self
        ticket = object()
        with self._cond:
            self._queue.append(ticket)
            while self._active >= self.limit or self._queue[0] is not ticket:
                self._cond.wait()
            self._queue.pop(0)
            self._active += 1
            self._cond.notify_all()
        return self

    def __exit__(self, *exc):
        if self.limit > 0:
            with self._cond:
                self._active -= 1
                self._cond.notify_all()


try:
    _inference_gate = _FairGate(int(os.getenv("INFERENCE_CONCURRENCY", "0")))
except ValueError:
    _inference_gate = _FairGate(0)

# brain for one camera ,processes one camera
# takes frames provided by reader.py and performs the processing pipeline
class CameraWorker(threading.Thread):
    def __init__(self, camera_id, source, config, device, half, phone_detector, pose_detector, event_manager, zone_manager, collector=None):
        super().__init__(daemon=True, name=f"worker-{camera_id}")
        # Optional continuous-learning collector; observe() is non-blocking.
        self.collector = collector
        self.camera_id = camera_id
        self.source = source
        self.config = config
        self.device = device
        self.half = half
        self.phone_detector = phone_detector
        self.pose_detector = pose_detector
        self.event_manager = event_manager
        self.zone_manager = zone_manager
        self.renderer = Renderer(config.display_width)
        self.reader = None
        self.zones = None
        self.zone_masks = None
        self.width = 0
        self.height = 0
        self.fps = 25.0
        self.safety = None
        self.running = True
        self.latest_raw = None
        self.latest_frame_number = -1
        self.latest_video_time = 0.0
        self.latest_persons = []
        self.latest_inside = {}
        self.head_down_states = {}
        self.phone_states = {}
        self.processed_sequence = 0
        self.state_lock = threading.Lock()
        self.fps_counter_start = time.perf_counter()
        self.processed_frames = 0
        self.processing_fps = 0.0
        self.startup_ready = threading.Event()
        self.error = None
        # Live-view bookkeeping. display_seq counts frames that finished processing; the JPEG for a
        # sequence number is encoded once and shared by every viewer.
        self.display_seq = 0
        self.latest_captured = 0.0       # monotonic capture time of latest_raw
        self.latest_captured_utc = 0.0   # UTC epoch capture time of latest_raw
        self._jpeg = None                # (seq, bytes, meta)
        self._jpeg_lock = threading.Lock()
        self.stream_clients = 0
        # diagnostics (EMA, milliseconds)
        self.age_at_start_ms = 0.0       # frame age when inference started
        self.inference_ms = 0.0
        self.encode_ms = 0.0
        self.render_to_wire_ms = 0.0     # capture -> JPEG ready
        self.worker_dropped = 0          # frames the reader produced that inference never saw
        self.frames_processed_total = 0
        self.person_ms = 0.0             # stage 1 (person model) time, EMA
        self.pose_ms = 0.0               # stage 2 (pose on crops) time, EMA
        self.pose_coverage = 1.0         # share of detected people that got a pose, EMA

    def prepare(self): #prepares one camera before the worker starts processing frames
        from camera.reader import CameraReader
        self.reader = CameraReader(self.camera_id, self.source)
        self.width, self.height, self.fps = self.reader.width, self.reader.height, self.reader.fps
        self.zones = self.zone_manager.load(self.camera_id, self.width, self.height)
        expected_zones = getattr(self.config, "zone_count", None)
        if self.zones is not None and expected_zones is not None and len(self.zones) != expected_zones:
            self.reader.stop()
            raise RuntimeError(
                f"Saved zone count ({len(self.zones)}) does not match "
                f"configured zone count ({expected_zones})"
            )
        self.reader.start()
        frame = None
        for _ in range(300):
            frame, _, _ = self.reader.get_latest()
            if frame is not None:
                break
            time.sleep(0.01)
        if frame is None:
            self.reader.stop()
            raise RuntimeError(f"{self.camera_id} did not produce a frame")
        if self.zones is None:
            self.reader.stop()
            raise RuntimeError("Zones must be defined in the dashboard before monitoring starts")
        self.zone_masks = self.zone_manager.masks(self.zones, self.width, self.height)
        self.safety = SafetyRules(self.camera_id, len(self.zones), self.event_manager, self.config)
        self.latest_raw = frame
        print(f"{self.camera_id}: {self.width}x{self.height} @ {self.fps:.2f} FPS | {len(self.zones)} zone(s)")
        return True

    def get_display(self, frame=None, video_time=None):
        """Annotated frame for the live view. By default the last PROCESSED frame; pass a newer frame
        (and its video time) to show the newest camera image with the latest detections drawn on it."""
        with self.state_lock:
            if frame is None:
                if self.latest_raw is None:
                    return None
                frame = self.latest_raw
                video_time = self.latest_video_time
            persons = [p.copy() for p in self.latest_persons]
            inside = {k: set(v) for k, v in self.latest_inside.items()}
            processing_fps = self.processing_fps
        frame = frame.copy()   # the renderer draws on its input; stored frames are shared and read-only
        return self.renderer.render(
            frame, self.camera_id, video_time, self.zones,
            persons, inside, self.safety, processing_fps,
        )

    def redraw_zones(self):
        frame, _, _ = self.reader.get_latest()
        if frame is None:
            return
        zones = self.zone_manager.setup_interactive(self.camera_id, frame)
        if zones is not None:
            self.zones = zones
            self.zone_masks = self.zone_manager.masks(zones, self.width, self.height)
            self.safety.reset_zones(len(zones))

    def _extract_persons(self, detections, video_time):
        persons = []
        for index, det in enumerate(detections):
            track_id = det["id"]
            # Track IDs can be absent briefly while the tracker initializes.
            # Negative temporary IDs let SafetyRules retain the detection and
            # transfer its state when a real tracker ID appears.
            if track_id is None:
                track_id = -(index + 1)
            x1, y1, x2, y2 = map(int, det["box"])
            confidence = det["confidence"]
            pose_xy = det["keypoints"]
            point_confidences = det["keypoint_conf"]
            if pose_xy is None:
                # Person found by the person model but no pose for them in this frame.
                pose_xy, point_confidences = [], []
            pose_keypoints = [
                (float(point[0]), float(point[1]), float(point_confidence))
                for point, point_confidence in zip(pose_xy, point_confidences)
            ]
            head_down = self.pose_detector.head_down_from_keypoints(
                pose_xy,
                point_confidences,
                y2 - y1,
                self.config.head_pose_keypoint_confidence,
                self.config.head_pose_keypoint_delta,
            )
            if head_down is not None:
                self.head_down_states[track_id] = (head_down, video_time)
            last_head_down, observed_at = self.head_down_states.get(
                track_id, (False, video_time)
            )
            persons.append({
                "id": int(track_id),
                "x1": x1,"y1": y1,
                "x2": x2,"y2": y2,
                "zone": self.zone_manager.person_zone(
                    self.zones,
                    x1,
                    y1,
                    x2,
                    y2,
                    self.config.zone_margin_px,
                ),
                "confidence": float(confidence),
                "head_down": (
                    last_head_down
                    and video_time - observed_at
                    <= self.config.head_pose_hold_seconds
                ),
                "pose_keypoints": pose_keypoints,
            })
        active_ids = {person["id"] for person in persons}
        for track_id, (_, observed_at) in list(self.head_down_states.items()):
            if (
                track_id not in active_ids
                and video_time - observed_at > self.config.track_grace_seconds
            ):
                self.head_down_states.pop(track_id, None)
        return persons

    def _check_phones(self, frame, persons, video_time, frame_number):
        self.processed_sequence += 1
        detection_interval = max(1, self.config.phone_detection_interval)
        should_detect = (
            (self.processed_sequence - 1) % detection_interval == 0
        )
        active_ids = set()

        for person in persons:
            track_id = person["id"]
            zone = person["zone"]
            active_ids.add(track_id)
            if zone is None or not person.get("head_down", False):
                self.phone_states.pop(track_id, None)
                person["phone_boxes"] = []
                person["phone_detected"] = False
                continue

            if should_detect:
                boxes = self.phone_detector.detect_in_person(
                    frame,
                    person["x1"],
                    person["y1"],
                    person["x2"],
                    person["y2"],
                )
                boxes = [
                    box for box in boxes
                    if self._phone_belongs_to_person(box, person)
                ]
                self.phone_states[track_id] = (
                    boxes,
                    self.processed_sequence,
                    video_time,
                )

            boxes, checked_sequence, _ = self.phone_states.get(
                track_id, ([], -1, video_time)
            )
            person["phone_boxes"] = boxes
            person["phone_detected"] = (
                bool(boxes)
                and self.processed_sequence - checked_sequence
                < detection_interval
            )

        for track_id, (_, _, checked_at) in list(self.phone_states.items()):
            if (
                track_id not in active_ids
                and video_time - checked_at > self.config.track_grace_seconds
            ):
                self.phone_states.pop(track_id, None)

    @staticmethod
    def _phone_belongs_to_person(phone_box, person):
        phone_center_x = (phone_box["x1"] + phone_box["x2"]) / 2
        phone_center_y = (phone_box["y1"] + phone_box["y2"]) / 2
        return (
            person["x1"] <= phone_center_x <= person["x2"]
            and person["y1"] <= phone_center_y <= person["y2"]
        )

    def _process_one(self, frame, frame_number, video_time, captured=None, captured_utc=None):
        try:
            started = time.monotonic()
            if captured:
                self.age_at_start_ms = self._ema(self.age_at_start_ms, (started - captured) * 1000.0)
            with _inference_gate:
                inference_started = time.monotonic()
                detections = self.pose_detector.detect(
                    frame,
                    self.config.person_tracker_config,
                    self.config.person_use_augment,
                )
                self.inference_ms = self._ema(self.inference_ms, (time.monotonic() - inference_started) * 1000.0)
            timing = getattr(self.pose_detector, "last_timing", None)
            if timing:
                self.person_ms = self._ema(self.person_ms, timing["person_ms"])
                self.pose_ms = self._ema(self.pose_ms, timing["pose_ms"])
            if detections:
                with_pose = sum(1 for d in detections if d["keypoints"] is not None)
                self.pose_coverage = self.pose_coverage * 0.9 + 0.1 * (with_pose / len(detections))
            persons = self._extract_persons(detections, video_time)
            self._check_phones(frame, persons, video_time, frame_number)
            persons, inside, events = self.safety.update(persons,video_time,len(self.zones))

            for event in events:
                screenshot_frame = frame
                if event["event_type"] == "HEAD_DOWN_PHONE_VIOLATION":
                    screenshot_frame = ZoneManager.draw(frame.copy(), self.zones)
                    event_track_ids = event["track_ids"]
                    for person in persons:
                        if person["id"] not in event_track_ids:
                            continue
                        cv2.rectangle(
                            screenshot_frame,
                            (person["x1"], person["y1"]),
                            (person["x2"], person["y2"]),
                            (0, 0, 255),
                            3,
                        )
                        cv2.putText(
                            screenshot_frame,
                            f"HEAD DOWN + PHONE VIOLATION | ID {person['id']}",
                            (person["x1"], max(25, person["y1"] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                        )
                        Renderer.draw_pose(
                            screenshot_frame,
                            person.get("pose_keypoints"),
                            self.config.head_pose_keypoint_confidence,
                        )
                        for phone_box in person.get("phone_boxes", []):
                            cv2.rectangle(
                                screenshot_frame,
                                (phone_box["x1"], phone_box["y1"]),
                                (phone_box["x2"], phone_box["y2"]),
                                (0, 0, 255),
                                2,
                            )
                self.event_manager.screenshot(
                    self.camera_id,
                    screenshot_frame,
                    video_time,
                    event["event_type"],
                    event["track_ids"],
                    event.get("zone"),
                    timestamp=event.get("timestamp"),
                )
            if self.collector is not None:
                self.collector.observe(self.camera_id, frame, persons, frame_number)
            display_persons = self.safety.get_display_persons(video_time)

            with self.state_lock:
                self.latest_persons = [p.copy()
                    for p in display_persons
                ]
                self.latest_inside = { k: set(v)
                    for k, v in inside.items()
                }
                # The reader never modifies a frame after storing it, so it is shared, not copied.
                self.latest_raw = frame
                self.latest_video_time = video_time
                self.latest_frame_number = frame_number
                self.latest_captured = captured or time.monotonic()
                self.latest_captured_utc = captured_utc or time.time()
                self.frames_processed_total += 1
                self.display_seq += 1

                self.processed_frames += 1
                elapsed = time.perf_counter() - self.fps_counter_start

                if elapsed >= 1.0:
                    self.processing_fps = self.processed_frames / elapsed

                    self.processed_frames = 0
                    self.fps_counter_start = time.perf_counter()

        except Exception as exc:
            self.error = exc
            self.running = False

            print(f"[{self.camera_id}] processing error: {exc}")

    @staticmethod
    def _ema(previous, value, weight=0.1):
        return value if previous == 0.0 else previous * (1 - weight) + value * weight

    def get_jpeg(self, after_seq=-1):
        """Live-view JPEG of the NEWEST camera frame with the latest detections drawn on it.

        Returns (jpeg_bytes, frame_number, meta), or None when there is no frame newer than `after_seq`.
        Live view is decoupled from inference: a slow detector delays the boxes by at most one inference
        time, never the picture. Encoded at most once per frame however many browsers watch, and never
        for a frame nobody asked for. Safe to call from any thread."""
        reader = self.reader
        if reader is None:
            return None
        frame, number, video_time, captured, captured_utc = reader.get_frame(copy=False)
        if frame is None or number <= after_seq:
            return None
        with self._jpeg_lock:
            cached = self._jpeg
            if cached is not None and cached[0] >= number:
                return cached[1], cached[0], cached[2]
            started = time.monotonic()
            annotated = self.get_display(frame, video_time)
            ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, LIVE_JPEG_QUALITY])
            if not ok:
                raise RuntimeError(f"Could not encode stream frame for {self.camera_id}")
            done = time.monotonic()
            self.encode_ms = self._ema(self.encode_ms, (done - started) * 1000.0)
            self.render_to_wire_ms = self._ema(self.render_to_wire_ms, (done - captured) * 1000.0)
            self._jpeg = (number, encoded.tobytes(),
                          {"captured_utc": captured_utc, "captured": captured, "encoded": done})
            return self._jpeg[1], number, self._jpeg[2]

    def diagnostics(self):
        """Per-stage video timings (milliseconds, smoothed). frame_age is measured with the monotonic
        clock on this machine, so it is immune to wall-clock differences between machines."""
        now = time.monotonic()
        reader = self.reader.diagnostics() if self.reader is not None else {}
        shown = self._jpeg[2]["captured"] if self._jpeg else 0.0
        displayed_age = (now - shown) * 1000.0 if shown else None
        detections_age = (now - self.latest_captured) * 1000.0 if self.latest_captured else None
        lag = reader.get("stream_lag_s")
        return {
            "camera_id": self.camera_id,
            "running": bool(self.running and self.is_alive()),
            "frame_age_ms": None if displayed_age is None else round(displayed_age),
            "detections_age_ms": None if detections_age is None else round(detections_age),
            "frame_age_at_inference_ms": round(self.age_at_start_ms),
            "inference_ms": round(self.inference_ms, 1),
            "person_ms": round(self.person_ms, 1),
            "pose_ms": round(self.pose_ms, 1),
            "pose_coverage": round(self.pose_coverage, 3),
            "encode_ms": round(self.encode_ms, 1),
            "capture_to_jpeg_ms": round(self.render_to_wire_ms),
            "stream_lag_s": lag,
            "capture_fps": reader.get("capture_fps"),
            "processing_fps": round(self.processing_fps, 1),
            "reader_skipped": reader.get("skipped_frames", 0),
            "worker_dropped": self.worker_dropped,
            "resyncs": reader.get("resyncs", 0),
            "stream_clients": self.stream_clients,
            "queue_size": 1,   # live view keeps exactly one frame (the newest); there is no backlog
        }

    def run(self):
        try:
            if self.safety is None:
                return
            last_frame = -1
            while self.running and not self.reader.stop_event.is_set():
                frame, frame_number, video_time, captured, captured_utc = self.reader.get_frame(copy=False)
                if frame is None:
                    if self.reader.finished:
                        break
                    time.sleep(0.002)
                    continue
                if frame_number == last_frame:
                    if self.reader.finished:
                        break
                    time.sleep(0.001)
                    continue
                if last_frame >= 0 and frame_number > last_frame + 1:
                    # frames the camera delivered while inference was busy: skipped on purpose,
                    # live monitoring always works on the newest frame.
                    self.worker_dropped += frame_number - last_frame - 1
                last_frame = frame_number
                self._process_one(frame, frame_number, video_time, captured, captured_utc)
                if self.reader.finished and frame_number >= self.reader.current_frame_number - 1:
                    break
        finally:
            self.running = False
            if self.reader is not None:
                self.reader.stop()

#  Worker gets the frame from Reader and check frame number has changed
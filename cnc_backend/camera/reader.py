import threading # runs the camers reader independently of the detection process
import time # controls timing and frame-reading speed
from pathlib import Path # checks whether a source is a local file
import cv2 # opens cameras/videos and reads frames
# only responsible for getting frames from the camera reading video/RTSP stream
import os
# TCP transport avoids smeared/grey frames from UDP packet loss; the timeouts
# (microseconds) make a dead stream fail fast so the reader can reconnect.
# nobuffer / low_delay stop FFmpeg from holding frames back to smooth playback, and max_delay
# bounds how long it may wait for reordering. Override everything with CAMERA_FFMPEG_OPTIONS.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = os.getenv(
    "CAMERA_FFMPEG_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|timeout;5000000|fflags;nobuffer|flags;low_delay|max_delay;500000")


def _env_float(key, default):
    try:
        return float(os.getenv(key, str(default)).strip())
    except ValueError:
        return default


MAX_FAILED_READS = 10      # consecutive failed reads before reconnecting
RECONNECT_MIN_DELAY = 1.0  # seconds
RECONNECT_MAX_DELAY = 30.0 # seconds
# A live stream that falls this far behind the camera clock is re-opened (0 disables). Over TCP
# nothing is ever dropped for us, so a reader that decodes slower than the camera produces falls
# further behind every second until it is re-synchronised with the live edge.
MAX_STREAM_LAG_SECONDS = _env_float("CAMERA_MAX_LAG_SECONDS", 3.0)
LAG_CHECK_SECONDS = 1.0
LAG_RESYNC_COOLDOWN = 15.0 # seconds between lag-triggered re-opens

class CameraReader(threading.Thread):
    def __init__(self, camera_id, source):
        super().__init__(daemon=True, name=f"reader-{camera_id}")
        self.camera_id = camera_id
        self.source = source
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open {camera_id}: {source}")
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.is_file = bool(self.total_frames > 0 and Path(str(source)).exists())
        self.latest_frame = None
        self.latest_frame_number = -1
        self.latest_video_time = 0.0
        self.latest_captured = 0.0      # time.monotonic() when the frame left the decoder
        self.latest_captured_utc = 0.0  # time.time() for the same instant (UTC epoch seconds)
        self.finished = False
        self.connected = True  # False while a dropped live stream is being re-opened
        self.stop_event = threading.Event()
        self.lock = threading.Lock()  # Lock protects shared variables while they are being updated or read.
        self.current_frame_number = 0
        # Live streams: frames are decoded continuously (grab) but only converted to BGR (retrieve)
        # when a consumer asked for one, so a busy detector does not pay for frames it never reads.
        self._want_frame = threading.Event()
        self._want_frame.set()
        # diagnostics
        self.skipped_frames = 0    # decoded but not converted (nobody was waiting)
        self.resyncs = 0           # re-opens triggered by lag
        self.stream_lag = None     # seconds behind the camera clock (None = unknown)
        self.capture_fps = 0.0
        self.read_ms = 0.0
        self._fps_started = time.perf_counter()
        self._fps_frames = 0

    def _reconnect(self, reason="stream lost"):
        # reopen a dropped live stream, retrying with backoff until it works or stop() is called.
        delay = RECONNECT_MIN_DELAY
        attempt = 0
        self.connected = False
        try:
            self.cap.release()
        except Exception:
            pass
        while not self.stop_event.is_set():
            attempt += 1
            print(f"[{self.camera_id}] {reason}, reconnecting (attempt {attempt})...")
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    self.cap = cap
                    self.connected = True
                    self._stream_origin = None  # re-anchor lag measurement on the new session
                    print(f"[{self.camera_id}] reconnected after {attempt} attempt(s)")
                    return True
            cap.release()
            # Sleep in small steps so stop() is honoured quickly.
            if self.stop_event.wait(delay):
                break
            delay = min(delay * 2, RECONNECT_MAX_DELAY)
        return False

    def _measure_lag(self, now):
        """Seconds the stream position trails wall-clock time since the stream was anchored.

        Uses the container timestamp (CAP_PROP_POS_MSEC), not frame counts, so it stays correct for
        cameras whose real frame rate differs from the advertised one. None when unavailable."""
        try:
            position = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        except Exception:
            return None
        if position <= 0:
            return None
        origin = getattr(self, "_stream_origin", None)
        if origin is None:
            self._stream_origin = now - position  # first frame of a session is taken as live
            return 0.0
        return max(0.0, (now - origin) - position)

    def _grab_and_store(self):
        """One decode step. Returns False when no frame was obtained."""
        started = time.perf_counter()
        split = hasattr(self.cap, "grab") and hasattr(self.cap, "retrieve")  # every OpenCV capture has both
        if self.is_file or not split or self._want_frame.is_set():
            ret, frame = self.cap.read() if (self.is_file or not split) else (self.cap.grab(), None)
            if ret and frame is None:       # live: decode done, convert only now
                ret, frame = self.cap.retrieve()
                self._want_frame.clear()
        else:
            # Nobody is waiting for a frame: keep decoding to stay at the live edge, skip the colour
            # conversion and the copy.
            if not self.cap.grab():
                return False
            self.skipped_frames += 1
            self._after_decode(started, None)
            return True
        if not ret:
            return False
        self._after_decode(started, frame)
        return True

    def _after_decode(self, started, frame):
        now_mono = time.monotonic()
        frame_number = self.current_frame_number
        self.current_frame_number += 1
        self.read_ms = self.read_ms * 0.9 + (time.perf_counter() - started) * 1000.0 * 0.1
        self._fps_frames += 1
        elapsed = time.perf_counter() - self._fps_started
        if elapsed >= 1.0:
            self.capture_fps = self._fps_frames / elapsed
            self._fps_frames, self._fps_started = 0, time.perf_counter()
        if frame is None:
            return
        # Keep frame size constant so zone masks stay valid if the camera
        # comes back at a different resolution.
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            if self.width > 0 and self.height > 0:
                frame = cv2.resize(frame, (self.width, self.height))
        video_time = frame_number / self.fps
        with self.lock:
            self.latest_frame = frame
            self.latest_frame_number = frame_number
            self.latest_video_time = video_time
            self.latest_captured = now_mono
            self.latest_captured_utc = time.time()

    def _check_lag(self):
        """Re-open the stream when it has fallen too far behind the camera. Returns True if it did."""
        if self.is_file or MAX_STREAM_LAG_SECONDS <= 0:
            return False
        now = time.monotonic()
        if now - self._last_lag_check < LAG_CHECK_SECONDS:
            return False
        self._last_lag_check = now
        lag = self._measure_lag(now)
        self.stream_lag = lag
        if lag is None or lag <= MAX_STREAM_LAG_SECONDS:
            self._lag_strikes = 0
            return False
        self._lag_strikes += 1
        if self._lag_strikes < 2 or now - self._last_resync < LAG_RESYNC_COOLDOWN:
            return False
        self._last_resync = now
        self._lag_strikes = 0
        self.resyncs += 1
        self._stream_origin = None
        return True

    def run(self):
        next_frame_time = time.perf_counter()
        failed_reads = 0
        self._last_lag_check = time.monotonic()
        self._last_resync = 0.0
        self._lag_strikes = 0
        self._stream_origin = None
        while not self.stop_event.is_set():
            if not self._grab_and_store():
                if self.is_file:
                    self.finished = True
                    break
                # Live RTSP stream: tolerate a few bad reads, then reconnect
                # instead of stopping the camera for good.
                failed_reads += 1
                if failed_reads < MAX_FAILED_READS:
                    time.sleep(0.05)
                    continue
                failed_reads = 0
                if not self._reconnect():
                    break
                continue
            failed_reads = 0

            if self._check_lag():
                lag = self.stream_lag
                if not self._reconnect(f"stream is {lag:.1f}s behind the camera (reader cannot keep up)"):
                    break
                self.stream_lag = 0.0
                continue

            if self.is_file:
                next_frame_time += 1.0 / self.fps
                sleep_time = next_frame_time - time.perf_counter()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                else:
                    next_frame_time = time.perf_counter()
            else:
                time.sleep(0.0005)

        self.cap.release()

    def get_latest(self, copy=True): # Updating the latest frame  called by worker.py
        """(frame, frame_number, video_time). Asking for a frame also tells a live reader to convert
        the next decoded frame, so a consumer always sees the newest one."""
        self._want_frame.set()
        with self.lock:
            if self.latest_frame is None:
                return None, -1, 0.0
            frame = self.latest_frame.copy() if copy else self.latest_frame
            return frame, self.latest_frame_number, self.latest_video_time

    def get_frame(self, copy=False):
        """Like get_latest() plus capture times: (frame, number, video_time, captured_monotonic, captured_utc).
        With copy=False the frame is shared: it is never modified after being stored, do not modify it."""
        self._want_frame.set()
        with self.lock:
            if self.latest_frame is None:
                return None, -1, 0.0, 0.0, 0.0
            frame = self.latest_frame.copy() if copy else self.latest_frame
            return (frame, self.latest_frame_number, self.latest_video_time,
                    self.latest_captured, self.latest_captured_utc)

    def diagnostics(self):
        return {"capture_fps": round(self.capture_fps, 1), "read_ms": round(self.read_ms, 1),
                "stream_lag_s": None if self.stream_lag is None else round(self.stream_lag, 2),
                "skipped_frames": self.skipped_frames, "resyncs": self.resyncs,
                "connected": bool(self.connected)}

    def stop(self): 
        self.stop_event.set()

# Camera - Reader reads a frame , Latest frame is stored
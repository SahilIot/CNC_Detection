"""Camera reader: a dropped live stream reconnects instead of stopping the camera."""
import time

import numpy as np

from camera import reader as reader_module


class FakeCapture:
    """Simulates an RTSP stream that drops after a few frames, then comes back."""
    opened = 0

    def __init__(self, source):
        FakeCapture.opened += 1
        self.generation = FakeCapture.opened
        self.reads = 0

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def get(self, prop):
        return {reader_module.cv2.CAP_PROP_FPS: 25.0, reader_module.cv2.CAP_PROP_FRAME_WIDTH: 64,
                reader_module.cv2.CAP_PROP_FRAME_HEIGHT: 48, reader_module.cv2.CAP_PROP_FRAME_COUNT: 0}.get(prop, 0)

    def read(self):
        self.reads += 1
        if self.generation == 1 and self.reads > 3:
            return False, None  # first connection dies
        size = (48, 64, 3) if self.generation != 2 else (96, 128, 3)  # comes back at another resolution
        return True, np.full(size, self.reads % 255, np.uint8)

    def release(self):
        pass


def test_live_stream_reconnects_and_keeps_frame_size(monkeypatch):
    FakeCapture.opened = 0
    monkeypatch.setattr(reader_module.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(reader_module, "RECONNECT_MIN_DELAY", 0.01)
    monkeypatch.setattr(reader_module.time, "sleep", lambda s: None)
    reader = reader_module.CameraReader("cam_test", "rtsp://example/stream")
    reader.start()
    deadline = time.time() + 5
    while time.time() < deadline and reader.current_frame_number < 20:
        time.sleep(0.01)
    reader.stop()
    reader.join(timeout=2)
    assert not reader.finished, "live stream must not finish on a dropped connection"
    assert FakeCapture.opened >= 2, "reader should have reopened the stream"
    frame, number, _ = reader.get_latest()
    assert reader.current_frame_number >= 20 and number >= 0   # live frames are converted lazily: the stored one may trail the decoded count
    assert frame.shape[:2] == (48, 64), "frames are resized back to the original size for zone masks"


class SplitCapture(FakeCapture):
    """Same stream, but with OpenCV's grab()/retrieve() pair like a real VideoCapture."""
    def grab(self):
        self._last = self.read()
        return self._last[0]

    def retrieve(self):
        return self._last


def test_live_reader_converts_frames_only_when_asked_and_reconnects(monkeypatch):
    SplitCapture.opened = 0
    FakeCapture.opened = 0
    monkeypatch.setattr(reader_module.cv2, "VideoCapture", SplitCapture)
    monkeypatch.setattr(reader_module, "RECONNECT_MIN_DELAY", 0.01)
    real_sleep = time.sleep
    monkeypatch.setattr(reader_module.time, "sleep", lambda s: real_sleep(0.0005))
    reader = reader_module.CameraReader("cam_split", "rtsp://example/stream")
    reader.start()
    deadline = time.time() + 5
    while time.time() < deadline and reader.current_frame_number < 40:
        time.sleep(0.01)
    skipped_while_idle = reader.skipped_frames
    assert skipped_while_idle > 0, "nobody asked for frames: decoded frames must not be converted/copied"
    frame, number, _, captured, captured_utc = reader.get_frame(copy=False)
    deadline = time.time() + 2
    while frame is None and time.time() < deadline:
        time.sleep(0.01)
        frame, number, _, captured, captured_utc = reader.get_frame(copy=False)
    reader.stop()
    reader.join(timeout=2)
    assert frame is not None and captured > 0 and captured_utc > 1e9
    assert FakeCapture.opened >= 2
    assert not reader.finished


def test_lag_fallback_by_frame_count_when_camera_has_no_timestamps():
    """POS_MSEC == 0 (some cameras): a reader decoding 10 fps of a 25 fps stream must be seen as behind."""
    r = reader_module.CameraReader.__new__(reader_module.CameraReader)
    r.fps = 25.0
    r.current_frame_number = 0
    assert r._measure_lag_by_count(100.0) == 0.0            # anchors the session
    r.current_frame_number = 100                              # 10 s later only 4 s of video decoded
    lag = r._measure_lag_by_count(110.0)
    assert 5.9 < lag < 6.1
    r.current_frame_number = 500                              # caught up: 20 s of video in 20 s
    assert r._measure_lag_by_count(120.0) == 0.0

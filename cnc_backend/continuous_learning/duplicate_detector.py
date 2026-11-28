# Main purpose is to prevent image collector from saving too many nearly identical frames.
import threading
from collections import deque
import cv2
import numpy as np

# Generate an image fingerprint
def dhash(frame, hash_size=8):
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(grey, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return f"{value:0{hash_size * hash_size // 4}x}"

# Compare two fingerprints
def hamming(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")

# Manages the history of image fingerprints for each camera
class DuplicateDetector:

    def __init__(self, max_distance=6, history_size=200):
        self.max_distance = max_distance
        self.history_size = history_size
        self._recent = {}
        self._lock = threading.Lock()
# Load history
    def seed(self, camera_id, hashes):
        with self._lock:
            history = self._recent.setdefault(camera_id, deque(maxlen=self.history_size))
            for value in hashes[-self.history_size:]:
                history.append(value)
# an image is duplicate or not
    def check(self, camera_id, frame_hash):
        with self._lock:
            history = self._recent.get(camera_id, ())
            closest = min((hamming(frame_hash, h) for h in history), default=None)
        return (closest is not None and closest <= self.max_distance), closest

    def add(self, camera_id, frame_hash):
        with self._lock:
            self._recent.setdefault(
                camera_id, deque(maxlen=self.history_size)
            ).append(frame_hash)

# Compare two actual images
def frame_difference(a, b, size=64):
    def prep(frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.resize(grey, (size, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    return float(np.abs(prep(a) - prep(b)).mean())
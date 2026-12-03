import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import config  # noqa: E402
from continuous_learning.db import LearningDB  # noqa: E402


def config_namespace(**overrides):
    ns = SimpleNamespace()
    for name in dir(config):
        if name.startswith("_"):
            continue
        value = getattr(config, name)
        if callable(value) or isinstance(value, ModuleType):
            continue
        setattr(ns, name, value)
    # Deterministic defaults for tests, independent of the local .env.
    ns.image_collection_enabled = True
    ns.routine_sampling_enabled = True
    ns.uncertainty_collection_enabled = True
    ns.routine_sample_interval = 30
    ns.uncertainty_min_interval = 10
    ns.max_images_per_camera_per_hour = 120
    ns.max_learning_storage_gb = 20
    ns.collection_queue_size = 16
    ns.auto_annotation_enabled = True
    ns.person_confidence = 0.40
    ns.phone_confidence = 0.50
    ns.phone_class_id = 67
    ns.head_pose_keypoint_confidence = 0.25
    ns.split_session_hours = 4
    ns.split_val_ratio = 0.2
    ns.split_test_ratio = 0.1
    ns.base_mix_ratio = 1.0
    ns.base_datasets = {"person": "", "phone": "", "pose": ""}
    for key, value in overrides.items():
        setattr(ns, key, value)
    return ns


@pytest.fixture
def cfg(tmp_path):
    return config_namespace(learning_dir=tmp_path / "learning")


@pytest.fixture
def db(tmp_path):
    return LearningDB(tmp_path / "learning" / "learning.sqlite3")


def textured_frame(seed=0, w=640, h=360):
    """A sharp, well-exposed synthetic frame; different seeds look different."""
    rng = np.random.default_rng(seed)
    frame = np.full((h, w, 3), 110, np.uint8)
    for _ in range(25):
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        color = tuple(int(c) for c in rng.integers(20, 235, 3))
        cv2.rectangle(frame, (x, y), (x + int(rng.integers(20, 120)), y + int(rng.integers(20, 120))), color, -1)
    noise = rng.integers(-6, 7, frame.shape)
    return np.clip(frame.astype(int) + noise, 0, 255).astype(np.uint8)


def person(pid=1, box=(100, 50, 200, 330), conf=0.9, zone=1, kp_conf=0.9, phones=()):
    x1, y1, x2, y2 = box
    kps = [(x1 + 10 + i * 3, y1 + 10 + i * 10, kp_conf) for i in range(17)]
    return {"id": pid, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": conf,
            "zone": zone, "head_down": False, "pose_keypoints": kps,
            "phone_boxes": [dict(p) for p in phones]}

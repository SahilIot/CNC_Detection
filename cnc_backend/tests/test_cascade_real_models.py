"""Scenario tests with the REAL weights (not stand-ins). Skipped automatically when the weights or sample
images are not available:

  CNC_TEST_PERSON=/opt/cnc/baseline_models/yolo11s.pt CNC_TEST_POSE=/opt/cnc/baseline_models/yolo11n-pose.pt \
  CNC_TEST_IMAGES=/path/with/bus.jpg_and_zidane.jpg  pytest tests/test_cascade_real_models.py -q

bus.jpg (4 people) and zidane.jpg (2 people standing close together) are the public Ultralytics sample images.
These run on whatever device is available (CPU or GPU); they validate behaviour, not speed.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

PERSON = os.getenv("CNC_TEST_PERSON", "")
POSE = os.getenv("CNC_TEST_POSE", "")
IMAGES = Path(os.getenv("CNC_TEST_IMAGES", "/nonexistent"))
pytestmark = pytest.mark.skipif(
    not (Path(PERSON).is_file() and Path(POSE).is_file() and (IMAGES / "bus.jpg").is_file()),
    reason="real weights / sample images not available")

try:
    import torch
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
except Exception:  # pragma: no cover
    DEVICE = "cpu"


@pytest.fixture(scope="module")
def bus():
    return cv2.imread(str(IMAGES / "bus.jpg"))


@pytest.fixture(scope="module")
def zidane():
    return cv2.imread(str(IMAGES / "zidane.jpg"))


def cascade(**kw):
    from detection.cascade_detector import CascadeDetector
    args = dict(person_confidence=0.35, person_image_size=640, pose_confidence=0.25, pose_image_size=320,
                keypoint_confidence=0.25, keypoint_delta=0.05, crop_padding=0.15)
    args.update(kw)
    return CascadeDetector(PERSON, POSE, DEVICE, DEVICE != "cpu", **args)


def test_three_or_more_people_all_counted_and_posed(bus):
    dets = cascade().detect(bus, "bytetrack.yaml", False, track=False)
    assert len(dets) == 4
    assert all(d["keypoints"] is not None for d in dets)


def test_keypoints_are_in_full_frame_coordinates_on_their_own_person(bus):
    for d in cascade().detect(bus, "bytetrack.yaml", False, track=False):
        x1, y1, x2, y2 = d["box"]
        px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        for (x, y), c in zip(d["keypoints"], d["keypoint_conf"]):
            if c >= 0.5:
                assert x1 - px <= x <= x2 + px and y1 - py <= y <= y2 + py


def test_people_standing_close_get_different_poses(zidane):
    dets = cascade().detect(zidane, "bytetrack.yaml", False, track=False)
    assert len(dets) == 2
    a, b = (d["keypoints"] for d in dets)
    assert a is not None and b is not None
    assert not np.allclose(a, b)                 # neighbours must not share one pose
    for d in dets:                               # each pose's nose is inside its own person's box
        x1, y1, x2, y2 = d["box"]
        assert x1 <= d["keypoints"][0][0] <= x2 and y1 <= d["keypoints"][0][1] <= y2


def test_partially_hidden_person_is_still_counted(bus):
    base = cascade().detect(bus, "bytetrack.yaml", False, track=False)
    target = max(base, key=lambda d: d["box"][2] - d["box"][0])
    x1, y1, x2, y2 = map(int, target["box"])
    hidden = bus.copy()
    cv2.rectangle(hidden, (x1, y1 + (y2 - y1) // 2), (x2, y2), (114, 114, 114), -1)   # lower half hidden
    dets = cascade().detect(hidden, "bytetrack.yaml", False, track=False)
    assert len(dets) >= len(base) - 1            # the hidden person may be lost, the others never
    assert sum(d["keypoints"] is not None for d in dets) >= 2


def test_crowded_scene_batches_every_person(bus):
    crowd = np.vstack([np.hstack([bus, bus]), np.hstack([bus, bus])])        # 16 people
    det = cascade(person_image_size=1280)
    dets = det.detect(crowd, "bytetrack.yaml", False, track=False)
    assert len(dets) >= 12
    assert det.last_timing["crops"] == len(dets)                              # one crop per person, one batch
    assert sum(d["keypoints"] is not None for d in dets) >= 0.8 * len(dets)


def test_person_without_usable_pose_is_still_reported(bus):
    # An unreachable pose threshold: no pose is accepted, but every person must still be counted.
    dets = cascade(pose_confidence=0.999).detect(bus, "bytetrack.yaml", False, track=False)
    assert len(dets) == 4
    assert all(d["keypoints"] is None for d in dets)


def test_people_entering_and_leaving_view_keep_their_ids(bus):
    det = cascade()
    w = bus.shape[1]
    seen_ids = []
    for cut in (w, w, w, int(w * 0.8), int(w * 0.6), int(w * 0.8), w, w):     # frame content slides out and back
        frame = bus.copy()
        frame[:, cut:] = 114
        dets = det.detect(frame, "bytetrack.yaml", False)
        seen_ids.append({d["id"] for d in dets if d["id"] is not None})
    assert len(seen_ids[0]) >= 3
    assert seen_ids[-1] and len(seen_ids[-1] - seen_ids[2]) <= 1              # at most one ID changed on return


def test_independent_cameras_have_independent_trackers(bus, zidane):
    cam_a, cam_b = cascade(), cascade()
    for _ in range(4):
        a = cam_a.detect(bus, "bytetrack.yaml", False)
        b = cam_b.detect(zidane, "bytetrack.yaml", False)
    assert len(a) == 4 and len(b) == 2
    assert cam_a.person_model is not cam_b.person_model                       # tracker lives in the model
    assert cam_a.pose is cam_b.pose                                           # pose model is shared


def test_hot_reload_swaps_model_and_frees_the_old_one(bus):
    import gc
    from detection import cascade_detector as cd
    first = cascade()
    first.detect(bus, "bytetrack.yaml", False, track=False)
    size_before = len(cd._pose_cache)
    second = cascade()                                                        # same weights: reuses the shared pose
    assert second.pose is first.pose and len(cd._pose_cache) == size_before
    del first, second
    gc.collect()
    assert len(cd._pose_cache) == 0                                           # unreferenced models are released

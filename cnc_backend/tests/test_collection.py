"""Phase 1: image filtering, duplicate detection and collection."""
import json

import cv2
import numpy as np

from conftest import person, textured_frame
from continuous_learning import image_filter
from continuous_learning.collector import Collector, UncertaintySignals
from continuous_learning.duplicate_detector import DuplicateDetector, dhash, hamming


class FakeClock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


# -- image_filter -----------------------------------------------------------
def test_sharp_frame_passes_quality():
    report = image_filter.analyse(textured_frame())
    assert report.ok, report.reasons
    assert report.lighting == "normal"


def test_blurry_dark_and_blank_frames_fail():
    blurred = cv2.GaussianBlur(textured_frame(), (41, 41), 0)
    assert "blurry" in " ".join(image_filter.analyse(blurred).reasons)
    dark = (textured_frame() * 0.05).astype(np.uint8)
    assert any("dark" in r for r in image_filter.analyse(dark).reasons)
    blank = np.full((360, 640, 3), 128, np.uint8)
    assert not image_filter.analyse(blank).ok


def test_corrupt_inputs_are_handled(tmp_path):
    assert not image_filter.analyse(None).ok
    assert not image_filter.analyse(np.zeros((0,), np.uint8)).ok
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a jpeg")
    assert image_filter.load_image(bad) is None
    assert image_filter.load_image(tmp_path / "missing.jpg") is None


# -- duplicate_detector ------------------------------------------------------
def test_dhash_near_duplicates_and_distinct_frames():
    a = textured_frame(1)
    noisy = np.clip(a.astype(int) + np.random.default_rng(9).integers(-4, 5, a.shape), 0, 255).astype(np.uint8)
    brighter = cv2.convertScaleAbs(a, alpha=1.0, beta=15)
    b = textured_frame(2)
    assert hamming(dhash(a), dhash(noisy)) <= 6
    assert hamming(dhash(a), dhash(brighter)) <= 6
    assert hamming(dhash(a), dhash(b)) > 6


def test_duplicate_detector_is_per_camera():
    det = DuplicateDetector(max_distance=6, history_size=3)
    h = dhash(textured_frame(1))
    det.add("cam1", h)
    assert det.check("cam1", h)[0]
    assert not det.check("cam2", h)[0]
    for seed in (2, 3, 4):  # history rolls over
        det.add("cam1", dhash(textured_frame(seed)))
    assert not det.check("cam1", h)[0]


# -- collector ---------------------------------------------------------------
def make_collector(db, cfg, tmp_path, clock=None):
    return Collector(db, cfg, tmp_path / "learning", clock=clock or FakeClock())


def test_routine_sampling_respects_interval(db, cfg, tmp_path):
    clock = FakeClock()
    col = make_collector(db, cfg, tmp_path, clock)
    assert col.observe("cam1", textured_frame(1), [person()]) == "routine"
    clock.t += 5
    assert col.observe("cam1", textured_frame(2), [person()]) is None  # within 30 s
    clock.t += 30
    assert col.observe("cam1", textured_frame(3), [person()]) == "routine"
    assert col.observe("cam2", textured_frame(4), []) == "routine"  # cameras independent
    col.drain()
    with db.connect() as conn:
        rows = conn.execute("SELECT camera_id, reason, status, path FROM images").fetchall()
    assert len(rows) == 3
    assert all(r["status"] == "pending" for r in rows)
    assert all((tmp_path / "learning" / r["path"]).is_file() for r in rows)


def test_duplicates_and_low_quality_are_not_stored(db, cfg, tmp_path):
    clock = FakeClock()
    col = make_collector(db, cfg, tmp_path, clock)
    frame = textured_frame(1)
    col.observe("cam1", frame, [])
    clock.t += 31
    col.observe("cam1", frame.copy(), [])  # same scene
    clock.t += 31
    col.observe("cam1", cv2.GaussianBlur(textured_frame(5), (41, 41), 0), [])
    col.drain()
    stats = col.stats["cam1"]
    assert stats["stored"] == 1
    assert stats["skipped_duplicate"] == 1
    assert stats["skipped_quality"] == 1


def test_uncertainty_triggers_collect_between_routine_samples(db, cfg, tmp_path):
    clock = FakeClock()
    col = make_collector(db, cfg, tmp_path, clock)
    col.observe("cam1", textured_frame(1), [person()])  # routine
    clock.t += 12
    low_conf = person(conf=0.45)  # below person_confidence + band (0.55)
    assert col.observe("cam1", textured_frame(2), [low_conf]) == "uncertain"
    clock.t += 2
    assert col.observe("cam1", textured_frame(3), [low_conf]) is None  # uncertainty min interval
    col.drain()
    with db.connect() as conn:
        row = conn.execute("SELECT triggers FROM images WHERE reason='uncertain'").fetchone()
    assert "low_person_confidence" in json.loads(row["triggers"])


def test_uncertainty_signals():
    cfg_like = type("C", (), dict(
        person_confidence=0.4, phone_confidence=0.5, uncertain_person_band=0.15,
        uncertain_phone_band=0.15, uncertain_keypoint_mean=0.45, occlusion_iou_threshold=0.3,
        lighting_change_threshold=25, track_churn_threshold=2))
    sig = UncertaintySignals()
    frame = textured_frame(1)
    confident = [person(1, (100, 50, 200, 330))]
    assert sig.evaluate(frame, confident, cfg_like, 1) == []
    overlapping = [person(1, (100, 50, 200, 330)), person(2, (120, 60, 220, 330))]
    assert "occlusion" in sig.evaluate(frame, overlapping, cfg_like, 1)
    assert "uncertain_phone" in sig.evaluate(
        frame, [person(phones=[{"x1": 120, "y1": 100, "x2": 140, "y2": 130, "confidence": 0.55}])], cfg_like, 1)
    assert "unreliable_pose" in sig.evaluate(frame, [person(kp_conf=0.1)], cfg_like, 1)
    assert "partially_visible" in sig.evaluate(frame, [person(box=(0, 50, 100, 330))], cfg_like, 1)
    assert "tracking_inconsistent" in sig.evaluate(frame, [person(pid=-1)], cfg_like, 1)
    sig.evaluate(frame, [], cfg_like, 5)
    dark = (frame * 0.3).astype(np.uint8)
    assert "lighting_change" in sig.evaluate(dark, [], cfg_like, 10)


def test_rate_limit_and_camera_disable(db, cfg, tmp_path):
    cfg.max_images_per_camera_per_hour = 2
    cfg.routine_sample_interval = 1
    clock = FakeClock()
    col = make_collector(db, cfg, tmp_path, clock)
    results = []
    for i in range(4):
        results.append(col.observe("cam1", textured_frame(i), []))
        clock.t += 2
    assert results.count("routine") == 2
    assert col.stats["cam1"]["rate_limited"] == 2
    with db.connect() as conn:
        conn.execute("INSERT INTO camera_settings (camera_id, collection_enabled, updated_at) VALUES ('cam9', 0, 'x')")
    col.invalidate_camera_settings()
    assert col.observe("cam9", textured_frame(7), []) is None


def test_storage_limit_and_full_queue(db, cfg, tmp_path):
    clock = FakeClock()
    cfg.collection_queue_size = 1
    col = make_collector(db, cfg, tmp_path, clock)
    assert col.observe("cam1", textured_frame(1), []) == "routine"
    assert col.observe("cam2", textured_frame(2), []) is None  # queue full -> dropped, not blocked
    assert col.stats["cam2"]["dropped_queue_full"] == 1
    col.drain()
    cfg.max_learning_storage_gb = 1e-9
    col._storage_bytes = None
    clock.t += 100
    assert col.observe("cam1", textured_frame(3), []) is None
    assert col.stats["cam1"]["storage_full"] == 1


def test_live_predictions_become_model_suggestions(db, cfg, tmp_path):
    col = make_collector(db, cfg, tmp_path)
    phone = {"x1": 130, "y1": 120, "x2": 150, "y2": 150, "confidence": 0.8}
    col.observe("cam1", textured_frame(1), [person(phones=[phone])])
    col.drain()
    with db.connect() as conn:
        rows = conn.execute("SELECT task, class_id, source, keypoints FROM annotations").fetchall()
    tasks = sorted(r["task"] for r in rows)
    assert tasks == ["person", "phone", "pose"]
    assert all(r["source"] == "model" for r in rows)
    pose = next(r for r in rows if r["task"] == "pose")
    assert len(json.loads(pose["keypoints"])) == 17
    assert next(r for r in rows if r["task"] == "phone")["class_id"] == 67


def test_observe_never_raises(db, cfg, tmp_path):
    col = make_collector(db, cfg, tmp_path)
    assert col.observe("cam1", "not a frame", [{"broken": True}]) is None

"""Phase 2: pre-annotation and the review workflow."""
import time
from datetime import datetime, timedelta, timezone

import pytest

from conftest import BACKEND, person, textured_frame
from continuous_learning import retention
from continuous_learning.annotation_manager import AnnotationManager, ReviewError
from continuous_learning.collector import Collector
from continuous_learning.pre_annotator import PreAnnotator


def collect(db, cfg, tmp_path, n=1, persons=None):
    clock = type("Clock", (), {"t": time.time() - 3600, "__call__": lambda self: self.t})()
    col = Collector(db, cfg, tmp_path / "learning", clock=clock)
    for i in range(n):
        col.observe(f"cam{i % 2}", textured_frame(i + 10), persons if persons is not None else [person()])
        clock.t += 31
    col.drain()
    with db.connect() as conn:
        return [r["id"] for r in conn.execute("SELECT id FROM images ORDER BY id")]


def manager(db, tmp_path):
    return AnnotationManager(db, tmp_path / "learning")


def test_review_lifecycle_and_audit(db, cfg, tmp_path):
    (image_id,) = collect(db, cfg, tmp_path)
    am = manager(db, tmp_path)
    image = am.get_image(image_id)
    assert image["status"] == "pending" and len(image["annotations"]) == 2  # person + pose
    with pytest.raises(ReviewError):
        am.approve(image_id, actor="")  # actor required
    am.approve(image_id, "admin", "looks right")
    assert am.get_image(image_id)["status"] == "approved"
    with pytest.raises(ReviewError):
        am.save_annotations(image_id, [], "admin")  # approved images are locked
    with pytest.raises(ReviewError):
        am.approve(image_id, "admin")  # cannot approve twice
    am.reopen(image_id, "admin")
    am.reject(image_id, "admin", "blurry person")
    image = am.get_image(image_id)
    assert image["status"] == "rejected"
    assert [h["action"] for h in image["history"]] == ["reject", "reopen", "approve"]
    actions = [e["action"] for e in db.audit_entries()]
    assert {"image.approve", "image.reopen", "image.reject"} <= set(actions)


def test_correct_add_remove_annotations(db, cfg, tmp_path):
    (image_id,) = collect(db, cfg, tmp_path)
    am = manager(db, tmp_path)
    anns = am.get_image(image_id)["annotations"]
    person_ann = next(a for a in anns if a["task"] == "person")
    pose_ann = next(a for a in anns if a["task"] == "pose")
    edited = [
        {"task": "person", "box": [person_ann["x1"] + 5, person_ann["y1"], person_ann["x2"], person_ann["y2"]],
         "source": "human"},
        {"task": "pose", "box": [pose_ann["x1"], pose_ann["y1"], pose_ann["x2"], pose_ann["y2"]],
         "keypoints": pose_ann["keypoints"], "source": "model", "confidence": 0.9},
        {"task": "phone", "box": [600, 10, 700, 60], "source": "human"},  # clamped to image
    ]
    image = am.save_annotations(image_id, edited, "admin")
    tasks = sorted((a["task"], a["source"]) for a in image["annotations"])
    assert tasks == [("person", "human"), ("phone", "human"), ("pose", "model")]
    phone = next(a for a in image["annotations"] if a["task"] == "phone")
    assert phone["class_id"] == 67 and phone["x2"] <= image["width"]
    with pytest.raises(ReviewError):
        am.save_annotations(image_id, [{"task": "pose", "box": [1, 1, 50, 50], "keypoints": [[0, 0, 2]]}], "admin")
    with pytest.raises(ReviewError):
        am.save_annotations(image_id, [{"task": "car", "box": [1, 1, 50, 50]}], "admin")
    # Remove everything -> valid background image.
    assert am.save_annotations(image_id, [], "admin")["annotations"] == []
    am.approve(image_id, "admin")


def test_filters_and_bulk(db, cfg, tmp_path):
    ids = collect(db, cfg, tmp_path, n=4)
    am = manager(db, tmp_path)
    assert am.list_images(camera_id="cam0")["total"] == 2
    assert am.list_images(task="pose")["total"] == 4
    result = am.bulk(ids[:3], "approve", "admin")
    assert result["done"] == ids[:3] and not result["errors"]
    assert am.list_images(status="approved")["total"] == 3
    assert am.bulk(ids[:1], "approve", "admin")["errors"]  # already approved
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert am.list_images(date_from="2000-01-01", date_to=today)["total"] == 4


def test_image_path_is_confined(db, cfg, tmp_path):
    (image_id,) = collect(db, cfg, tmp_path)
    am = manager(db, tmp_path)
    assert am.image_path(image_id).is_file()
    with db.connect() as conn:
        conn.execute("UPDATE images SET path = '../../etc/passwd' WHERE id = ?", (image_id,))
    with pytest.raises(ReviewError):
        am.image_path(image_id)


def test_camera_collection_settings(db, tmp_path):
    am = manager(db, tmp_path)
    am.set_camera_settings("cam1", "admin", collection_enabled=False, routine_interval=60)
    (row,) = am.camera_settings()
    assert row["collection_enabled"] == 0 and row["routine_interval"] == 60


def test_retention_deletes_old_pending_and_rejected(db, cfg, tmp_path):
    ids = collect(db, cfg, tmp_path, n=3)
    am = manager(db, tmp_path)
    am.reject(ids[0], "admin")
    am.approve(ids[1], "admin")
    paths = [am.image_path(i) for i in ids]
    cfg.retention_pending_days, cfg.retention_rejected_days, cfg.retention_approved_days = 30, 7, 0
    future = datetime.now(timezone.utc) + timedelta(days=10)
    assert retention.cleanup(db, tmp_path / "learning", cfg, now=future) == {"pending": 0, "rejected": 1, "corrupt": 0}
    assert not paths[0].exists() and paths[1].exists() and paths[2].exists()
    far = datetime.now(timezone.utc) + timedelta(days=40)
    retention.cleanup(db, tmp_path / "learning", cfg, now=far)
    assert not paths[2].exists() and paths[1].exists()  # approved kept forever (0 days)


@pytest.mark.skipif(not (BACKEND / "models" / "yolo11s-pose.pt").is_file(), reason="pose weights not present")
def test_pre_annotator_runs_real_models():
    models = BACKEND / "models"
    phone = models / "yolo11s.pt" if (models / "yolo11s.pt").is_file() else models / "yolo12n.pt"
    pa = PreAnnotator({"pose": models / "yolo11s-pose.pt", "phone": phone}, device="cpu", half=False,
                      phone_class_id=67, keypoint_threshold=0.25, image_size=320)
    suggestions = pa.annotate(textured_frame(3))
    assert isinstance(suggestions, list)
    for s in suggestions:
        assert s["task"] in ("person", "pose", "phone")
        if s["task"] == "pose":
            assert len(s["keypoints"]) == 17


def test_pre_annotator_person_falls_back_to_pose_model_when_no_person_path(monkeypatch):
    """A PreAnnotator built without a person model path must still annotate people with the pose model."""
    import ultralytics
    loaded = []

    class FakeBoxes:
        xyxy = type("T", (), {"cpu": lambda self: type("N", (), {"numpy": lambda s: __import__("numpy").array([[1.0, 2.0, 30.0, 40.0]])})()})()
        conf = type("T", (), {"cpu": lambda self: type("N", (), {"numpy": lambda s: __import__("numpy").array([0.9])})()})()

    class FakeResult:
        boxes = FakeBoxes()
        keypoints = None

    class FakeYOLO:
        def __init__(self, path):
            loaded.append(path)

        def predict(self, *a, **k):
            return [FakeResult()]

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    pa = PreAnnotator({"pose": "pose.pt", "phone": "phone.pt"}, device="cpu", half=False,
                      phone_class_id=67, keypoint_threshold=0.25, image_size=320)
    suggestions = pa.annotate(textured_frame(3), tasks=("person", "pose"))
    assert [s["task"] for s in suggestions] == ["person"]
    assert loaded == ["pose.pt"], "the pose weights are loaded once and shared by both tasks"
    with pytest.raises(KeyError):
        pa._model("unknown")

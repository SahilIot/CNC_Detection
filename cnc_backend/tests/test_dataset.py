"""Phase 3: dataset generation, splitting, versioning and export."""
import zipfile
from collections import defaultdict

import cv2
import pytest
import yaml

from conftest import textured_frame
from continuous_learning.dataset_manager import DatasetError, DatasetManager, label_lines, split_for
from helpers import add_image, seed_sessions


def test_split_is_deterministic_and_roughly_proportional():
    keys = [f"cam1|2026-01-{d:02d}|{b:02d}" for d in range(1, 29) for b in range(6)]
    splits = [split_for(k, 0.2, 0.1) for k in keys]
    assert splits == [split_for(k, 0.2, 0.1) for k in keys]
    share = {s: splits.count(s) / len(splits) for s in ("train", "val", "test")}
    assert 0.55 < share["train"] < 0.85 and 0.1 < share["val"] < 0.3 and 0.03 < share["test"] < 0.2


def test_only_approved_images_and_sessions_never_leak(db, cfg, tmp_path):
    storage = tmp_path / "learning"
    seed_sessions(db, storage, sessions=15, per_session=3)
    add_image(db, storage, "cam1", "cam1|2026-12-01|00", 999, status="pending")
    add_image(db, storage, "cam1", "cam1|2026-12-01|01", 998, status="rejected")
    dm = DatasetManager(db, storage, cfg)
    ds = dm.build("person", "admin")
    assert ds["version"] == 1
    stats = ds["stats"]
    assert sum(stats["new_images"].values()) == 45  # pending/rejected excluded
    with db.connect() as conn:
        rows = conn.execute(
            """SELECT i.session_key, d.split FROM dataset_items d JOIN images i ON i.id = d.image_id
               WHERE d.dataset_version_id = ?""", (ds["id"],)).fetchall()
    session_splits = defaultdict(set)
    for r in rows:
        session_splits[r["session_key"]].add(r["split"])
    assert all(len(s) == 1 for s in session_splits.values()), "a session was split across sets"
    # Fixed validation set: rebuilding keeps every image in the same split.
    ds2 = dm.build("person", "admin")
    assert ds2["version"] == 2
    with db.connect() as conn:
        again = {(r["image_id"], r["split"]) for r in conn.execute(
            "SELECT image_id, split FROM dataset_items WHERE dataset_version_id = ?", (ds2["id"],))}
        first = {(r["image_id"], r["split"]) for r in conn.execute(
            "SELECT image_id, split FROM dataset_items WHERE dataset_version_id = ?", (ds["id"],))}
    assert again == first


def test_yolo_files_for_each_task(db, cfg, tmp_path):
    storage = tmp_path / "learning"
    seed_sessions(db, storage, sessions=12, per_session=2)
    dm = DatasetManager(db, storage, cfg)
    for task in ("person", "phone", "pose"):
        ds = dm.build(task, "admin")
        root = tmp_path / "learning" / "datasets" / task / "v001"
        data = yaml.safe_load((root / "data.yaml").read_text())
        assert data["train"] == "images/train" and (root / data["val"]).is_dir()
        labels = list((root / "labels" / "train").glob("*.txt"))
        assert labels and len(labels) == len(list((root / "images" / "train").glob("*.jpg")))
        line = labels[0].read_text().splitlines()[0].split()
        if task == "pose":
            assert data["kpt_shape"] == [17, 3] and len(line) == 5 + 17 * 3
        elif task == "phone":
            assert line[0] == "67" and data["names"][67] == "cell phone"
        else:
            assert line[0] == "0" and len(line) == 5
        assert all(0 <= float(v) <= 1 for v in line[1:5])
        assert ds["stats"]["splits"]["train"] > 0


def test_pose_skips_people_without_keypoints(db, cfg, tmp_path):
    storage = tmp_path / "learning"
    seed_sessions(db, storage, sessions=12, per_session=2)
    add_image(db, storage, "cam1", "cam1|2026-12-02|00", 500, with_pose=False)
    dm = DatasetManager(db, storage, cfg)
    ds = dm.build("pose", "admin")
    assert ds["stats"]["skipped"] == {"person_without_keypoints": 1}


def test_background_images_produce_empty_labels():
    assert label_lines("phone", [{"task": "person", "class_id": 0, "x1": 0, "y1": 0, "x2": 10, "y2": 10}], 100, 100) == []


def test_needs_val_split_and_approved_images(db, cfg, tmp_path):
    storage = tmp_path / "learning"
    dm = DatasetManager(db, storage, cfg)
    with pytest.raises(DatasetError, match="No approved images"):
        dm.build("person", "admin")
    add_image(db, storage, "cam1", "only-one-session", 1)
    with pytest.raises(DatasetError, match="train and val"):
        dm.build("person", "admin")
    assert dm.list() == []  # failed builds leave no version behind


def test_base_examples_are_mixed_in_not_replaced(db, cfg, tmp_path):
    storage = tmp_path / "learning"
    seed_sessions(db, storage, sessions=12, per_session=2)
    base = tmp_path / "coco_subset"
    for i in range(30):
        img = base / "images" / "train2017" / f"{i:012d}.jpg"
        img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img), textured_frame(100 + i, 160, 120))
        lbl = base / "labels" / "train2017" / f"{i:012d}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.05 0.05\n67 0.3 0.3 0.05 0.08\n")
    cfg.base_datasets = {"person": str(base), "phone": str(base), "pose": ""}
    cfg.base_mix_ratio = 0.5
    dm = DatasetManager(db, storage, cfg)
    ds = dm.build("phone", "admin")
    assert sum(ds["stats"]["base_images"].values()) == 12  # 0.5 x 24 new images
    root = storage / "datasets" / "phone" / "v001"
    base_label = next((root / "labels").rglob("base_*.txt")).read_text().split()
    assert base_label[0] == "67" and len(base_label) == 5  # only phone class kept
    assert dm.overview()["tasks"]["phone"]["base_examples"] == 30


def test_export_zip_is_portable(db, cfg, tmp_path):
    storage = tmp_path / "learning"
    seed_sessions(db, storage, sessions=12, per_session=2)
    dm = DatasetManager(db, storage, cfg)
    ds = dm.build("person", "admin")
    archive = dm.export(ds["id"], tmp_path / "out")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        assert "data.yaml" in names and any(n.startswith("labels/train/") for n in names)
        assert yaml.safe_load(zf.read("data.yaml"))["path"] == "."

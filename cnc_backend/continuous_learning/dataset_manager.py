# Image collector collects images -> Human reviews and approves them -> Dataset Manager prepares training data -> Training Manager fine-tunes your existing YOLO model.
import hashlib
import json
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .db import TASKS, row_dict, utc_now

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]
# Pose estimation keypoints are defined in the COCO dataset.
POSE_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


class DatasetError(RuntimeError):
    pass

# Dividing images into train,validation and test
def split_for(key, val_ratio, test_ratio):
    u = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if u < test_ratio:
        return "test"
    if u < test_ratio + val_ratio:
        return "val"
    return "train"

# Places an imae into the new dataset
def _link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)

# Converting bounding boxes into YOLO format
def _norm_box(x1, y1, x2, y2, w, h):
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    return [min(1, max(0, v)) for v in (cx, cy, bw, bh)]

# Creating YOLO annotation files.
def label_lines(task, annotations, width, height):
    lines = []
    for a in annotations:
        if a["task"] != task:
            continue
        box = _norm_box(a["x1"], a["y1"], a["x2"], a["y2"], width, height)
        parts = [str(int(a["class_id"]))] + [f"{v:.6f}" for v in box]
        if task == "pose":
            for kx, ky, vis, *_ in a["keypoints"]:
                if int(vis) == 0:
                    parts += ["0", "0", "0"]
                else:
                    parts += [f"{min(1, max(0, kx / width)):.6f}", f"{min(1, max(0, ky / height)):.6f}",
                              str(int(vis))]
        lines.append(" ".join(parts))
    return lines


class DatasetManager:
    def __init__(self, db, storage_dir, cfg):
        self.db = db
        self.storage_dir = Path(storage_dir).resolve()
        self.datasets_dir = self.storage_dir / "datasets"
        self.cfg = cfg

    # loading the original training dataset
    def base_examples(self, task):
        base = (self.cfg.base_datasets or {}).get(task) or ""
        if not base:
            return []
        root = Path(base).expanduser()
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[1] / root
        images_root = root / "images"
        if not images_root.is_dir():
            return []
        keep_class = {"person": {0}, "phone": {int(self.cfg.phone_class_id)}, "pose": {0}}[task]
        examples = []
        for image in sorted(images_root.rglob("*")):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = root / "labels" / image.relative_to(images_root).with_suffix(".txt")
            lines = []
            if label.is_file():
                for line in label.read_text().splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    if int(float(parts[0])) in keep_class:
                        if task != "pose":
                            parts = parts[:5]  # drop segmentation/keypoints for detection
                        lines.append(" ".join(parts))
            examples.append({"image": image, "lines": lines, "key": str(image.relative_to(root))})
        return examples

    # datatset version management
    def next_version(self, task):
        with self.db.connect() as conn:
            row = conn.execute("SELECT MAX(version) AS v FROM dataset_versions WHERE task = ?",
                               (task,)).fetchone()
        return (row["v"] or 0) + 1
# Selecting approved images
    def _approved(self, task):
        with self.db.connect() as conn:
            images = [row_dict(r) for r in conn.execute(
                "SELECT * FROM images WHERE status = 'approved' ORDER BY captured_at")]
            annotations = defaultdict(list)
            for r in conn.execute(
                    "SELECT a.* FROM annotations a JOIN images i ON i.id = a.image_id WHERE i.status='approved'"):
                a = row_dict(r, ("keypoints",))
                annotations[a["image_id"]].append(a)
        usable, skipped = [], Counter()
        for image in images:
            anns = annotations.get(image["id"], [])
            if task == "pose":
                people = [a for a in anns if a["task"] == "person"]
                poses = [a for a in anns if a["task"] == "pose"]
                # A person without keypoints would teach the pose model that
                # the person is background; skip such images for pose.
                if len(poses) < len(people):
                    skipped["person_without_keypoints"] += 1
                    continue
            path = self.storage_dir / image["path"]
            if not path.is_file():
                skipped["missing_file"] += 1
                continue
            usable.append((image, anns, path))
        return usable, skipped

    def build(self, task, actor, notes=None, seed=0):
        if task not in TASKS:
            raise DatasetError(f"Unknown task {task!r}")
        cfg = self.cfg
        usable, skipped = self._approved(task)
        if not usable:
            raise DatasetError(f"No approved images available for the {task} dataset")
        version = self.next_version(task)
        root = self.datasets_dir / task / f"v{version:03d}"
        if root.exists():
            shutil.rmtree(root)
        items = []
        stats = {"new": Counter(), "base": Counter(), "boxes": Counter(), "cameras": Counter(),
                 "lighting": Counter(), "sessions": defaultdict(set), "skipped": dict(skipped)}
        for image, anns, path in usable:
            split = split_for(image["session_key"], cfg.split_val_ratio, cfg.split_test_ratio)
            name = f"cl_{image['id']:07d}{path.suffix.lower()}"
            _link_or_copy(path, root / "images" / split / name)
            lines = label_lines(task, anns, image["width"], image["height"])
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split / Path(name).with_suffix(".txt")).write_text("\n".join(lines))
            items.append((image["id"], "collected", split, name))
            stats["new"][split] += 1
            stats["boxes"][split] += len(lines)
            stats["cameras"][image["camera_id"]] += 1
            stats["lighting"][image["lighting"] or "unknown"] += 1
            stats["sessions"][split].add(image["session_key"])

        base = self.base_examples(task)
        if base:
            budget = int(round(cfg.base_mix_ratio * len(usable)))
            rng = random.Random(seed + version)
            chosen = rng.sample(base, min(budget, len(base))) if budget < len(base) else base
            for ex in chosen:
                split = split_for("base:" + ex["key"], cfg.split_val_ratio, cfg.split_test_ratio)
                name = "base_" + hashlib.sha1(ex["key"].encode()).hexdigest()[:12] + ex["image"].suffix.lower()
                _link_or_copy(ex["image"], root / "images" / split / name)
                (root / "labels" / split).mkdir(parents=True, exist_ok=True)
                (root / "labels" / split / Path(name).with_suffix(".txt")).write_text("\n".join(ex["lines"]))
                items.append((None, "base", split, name))
                stats["base"][split] += 1

        counts = {s: stats["new"][s] + stats["base"][s] for s in ("train", "val", "test")}
        if counts["train"] == 0 or counts["val"] == 0:
            shutil.rmtree(root, ignore_errors=True)
            raise DatasetError(
                f"The {task} dataset needs images in both train and val splits "
                f"(got train={counts['train']}, val={counts['val']}). Splits are assigned per "
                f"recording session ({cfg.split_session_hours} h blocks per camera), so approve images "
                f"from more cameras/time periods, or configure LEARNING_BASE_DATASET_{task.upper()}.")
        for split in ("train", "val", "test"):
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)

        data = {"path": str(root), "train": "images/train", "val": "images/val",
                "test": "images/test" if counts["test"] else "images/val"}
        if task == "pose":
            data.update({"names": {0: "person"}, "kpt_shape": [17, 3], "flip_idx": POSE_FLIP_IDX})
        else:
            data["names"] = dict(enumerate(COCO_NAMES))
        (root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

        summary = {
            "splits": counts,
            "new_images": dict(stats["new"]), "base_images": dict(stats["base"]),
            "labels": dict(stats["boxes"]), "cameras": dict(stats["cameras"]),
            "lighting": dict(stats["lighting"]),
            "sessions": {k: len(v) for k, v in stats["sessions"].items()},
            "skipped": stats["skipped"],
            "test_split_is_val": not counts["test"],
        }
        with self.db.connect() as conn:
            cur = conn.execute(
                """INSERT INTO dataset_versions (task, version, path, stats, notes, created_by, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (task, version, str(root), json.dumps(summary), notes, actor, utc_now()))
            dataset_id = cur.lastrowid
            conn.executemany(
                "INSERT INTO dataset_items (dataset_version_id, image_id, source, split, file_name) VALUES (?, ?, ?, ?, ?)",
                [(dataset_id, *item) for item in items])
            self.db.audit(actor, "dataset.build", f"{task}:v{version}", summary["splits"], conn=conn)
        return self.get(dataset_id)

    # -- queries 
    def get(self, dataset_id):
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM dataset_versions WHERE id = ?", (dataset_id,)).fetchone()
        if row is None:
            raise DatasetError(f"Dataset {dataset_id} not found")
        return row_dict(row, ("stats",))

    def list(self, task=None):
        sql = "SELECT * FROM dataset_versions"
        params = ()
        if task:
            sql += " WHERE task = ?"
            params = (task,)
        with self.db.connect() as conn:
            return [row_dict(r, ("stats",)) for r in conn.execute(sql + " ORDER BY task, version DESC", params)]

    def latest(self, task):
        versions = self.list(task)
        return versions[0] if versions else None

    def overview(self):
        approved_by_task = {}
        for task in TASKS:
            usable, skipped = self._approved(task)
            approved_by_task[task] = {"approved_images": len(usable), "skipped": dict(skipped),
                                      "base_examples": len(self.base_examples(task)),
                                      "base_dataset": (self.cfg.base_datasets or {}).get(task) or None}
        return {"tasks": approved_by_task, "versions": self.list()}

    def export(self, dataset_id, out_dir=None):
        dataset = self.get(dataset_id)
        root = Path(dataset["path"])
        out_dir = Path(out_dir or self.storage_dir / "exports")
        out_dir.mkdir(parents=True, exist_ok=True)
        archive = out_dir / f"{dataset['task']}_v{dataset['version']:03d}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    arcname = file.relative_to(root)
                    if file.name == "data.yaml":
                        data = yaml.safe_load(file.read_text())
                        data["path"] = "."  # portable
                        zf.writestr(str(arcname), yaml.safe_dump(data, sort_keys=False))
                    else:
                        zf.write(file, arcname)
        return archive

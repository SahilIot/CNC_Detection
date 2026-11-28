# AI collect images => suggest what it detects -> a human reviews the results -> approved annotations become training data.
import json
from pathlib import Path

from .collector import insert_annotation
from .db import TASKS, row_dict, utc_now

KEYPOINT_COUNT = 17 # Coco human pose model uss 17 body keypoints.

# Custom error class
class ReviewError(ValueError):
    pass

# This initializes the annotation management system.
class AnnotationManager:
    def __init__(self, db, storage_dir, phone_class_id=67):
        self.db = db
        self.storage_dir = Path(storage_dir).resolve()
        self.phone_class_id = phone_class_id

    # retrieves images from the db based on filters
    def list_images(self, status=None, camera_id=None, date_from=None, date_to=None,
                    reason=None, task=None, limit=50, offset=0):
        where, params = [], []
        if status:
            where.append("i.status = ?"); params.append(status)
        if camera_id:
            where.append("i.camera_id = ?"); params.append(camera_id)
        if date_from:
            where.append("i.captured_at >= ?"); params.append(date_from)
        if date_to:
            where.append("i.captured_at < ?"); params.append(date_to + "T99")  # inclusive day
        if reason:
            where.append("i.reason = ?"); params.append(reason)
        if task:
            where.append("EXISTS (SELECT 1 FROM annotations a WHERE a.image_id = i.id AND a.task = ?)")
            params.append(task)
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        with self.db.connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) AS n FROM images i {clause}", params).fetchone()["n"]
            rows = conn.execute(
                f"""SELECT i.*,
                       (SELECT COUNT(*) FROM annotations a WHERE a.image_id = i.id AND a.task='person') AS n_person,
                       (SELECT COUNT(*) FROM annotations a WHERE a.image_id = i.id AND a.task='phone') AS n_phone,
                       (SELECT COUNT(*) FROM annotations a WHERE a.image_id = i.id AND a.task='pose') AS n_pose
                    FROM images i {clause}
                    ORDER BY i.captured_at DESC, i.id DESC LIMIT ? OFFSET ?""",
                params + [int(limit), int(offset)],
            ).fetchall()
            cameras = [r["camera_id"] for r in conn.execute(
                "SELECT DISTINCT camera_id FROM images ORDER BY camera_id")]
        return {"total": total, "items": [row_dict(r, ("triggers",)) for r in rows], "cameras": cameras}
# Getting one image and its annotations
    def get_image(self, image_id):
        with self.db.connect() as conn:
            image = row_dict(conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone(),
                             ("triggers",))
            if image is None:
                raise ReviewError(f"Image {image_id} not found")
            annotations = [row_dict(r, ("keypoints",)) for r in conn.execute(
                "SELECT * FROM annotations WHERE image_id = ? ORDER BY task, id", (image_id,))]
            history = [row_dict(r) for r in conn.execute(
                "SELECT * FROM annotation_approvals WHERE image_id = ? ORDER BY id DESC", (image_id,))]
        image["annotations"] = annotations
        image["history"] = history
        return image
# Finding the image file safely
    def image_path(self, image_id):
        with self.db.connect() as conn:
            row = conn.execute("SELECT path FROM images WHERE id = ?", (image_id,)).fetchone()
        if row is None:
            raise ReviewError(f"Image {image_id} not found")
        path = (self.storage_dir / row["path"]).resolve()
        if self.storage_dir not in path.parents:
            raise ReviewError("Invalid image path")
        return path

    #  responsible to check whether the annotation is valid before saying it
    def _validate(self, image, annotation):
        task = annotation.get("task")
        if task not in TASKS:
            raise ReviewError(f"Unknown task {task!r}")
        try:
            x1, y1, x2, y2 = (float(v) for v in annotation["box"])
        except (KeyError, TypeError, ValueError):
            raise ReviewError("Each annotation needs box [x1, y1, x2, y2]") from None
        w, h = image["width"], image["height"]
        x1, x2 = sorted((max(0.0, min(w, x1)), max(0.0, min(w, x2))))
        y1, y2 = sorted((max(0.0, min(h, y1)), max(0.0, min(h, y2))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            raise ReviewError("Box is too small (minimum 2 px)")
        class_id = 0 if task in ("person", "pose") else int(annotation.get("class_id", self.phone_class_id))
        keypoints = None
        if task == "pose":
            keypoints = annotation.get("keypoints")
            if not isinstance(keypoints, list) or len(keypoints) != KEYPOINT_COUNT:
                raise ReviewError(f"Pose annotations need exactly {KEYPOINT_COUNT} keypoints")
            clean = []
            for kp in keypoints:
                kx, ky, vis = float(kp[0]), float(kp[1]), int(kp[2])
                conf = float(kp[3]) if len(kp) > 3 and kp[3] is not None else None
                if vis not in (0, 1, 2):
                    raise ReviewError("Keypoint visibility must be 0, 1 or 2")
                clean.append([max(0.0, min(w, kx)), max(0.0, min(h, ky)), vis, conf])
            keypoints = clean
        source = annotation.get("source") if annotation.get("source") in ("model", "human") else "human"
        return {"task": task, "class_id": class_id, "box": [x1, y1, x2, y2],
                "confidence": annotation.get("confidence") if source == "model" else None,
                "keypoints": keypoints, "model_version": annotation.get("model_version"),
                "source": source}
# Saves the reviewed annotations
    def save_annotations(self, image_id, annotations, actor):
        # Replace an image's annotations with the reviewed set.
        image = self.get_image(image_id)
        if image["status"] != "pending":
            raise ReviewError("Only pending images can be edited; reopen the image first")
        cleaned = [self._validate(image, a) for a in annotations]
        now = utc_now()
        with self.db.connect() as conn:
            conn.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
            for a in cleaned:
                insert_annotation(conn, image_id, a, a["source"], now)
            self.db.audit(actor, "annotations.save", f"image:{image_id}",
                          {"count": len(cleaned),
                           "human": sum(a["source"] == "human" for a in cleaned)}, conn=conn)
        return self.get_image(image_id)
# Replaced AI-generated suggestions without deleting human annotations.
    def replace_model_suggestions(self, image_id, suggestions, tasks, actor):
        # Swap model suggestions for the given tasks, keeping human edits.
        image = self.get_image(image_id)
        if image["status"] != "pending":
            raise ReviewError("Only pending images can be re-annotated")
        now = utc_now()
        with self.db.connect() as conn:
            for task in tasks:
                conn.execute("DELETE FROM annotations WHERE image_id = ? AND task = ? AND source = 'model'",
                             (image_id, task))
            for s in suggestions:
                if s["task"] in tasks:
                    insert_annotation(conn, image_id, s, "model", now)
            self.db.audit(actor, "annotations.reannotate", f"image:{image_id}",
                          {"tasks": list(tasks), "suggestions": len(suggestions)}, conn=conn)
        return self.get_image(image_id)

    # decisions - Approve,reject and reopen images
    def _decide(self, image_id, action, new_status, allowed_from, actor, note=None):
        if not actor:
            raise ReviewError("An administrator name is required")
        now = utc_now()
        with self.db.connect() as conn:
            row = conn.execute("SELECT status FROM images WHERE id = ?", (image_id,)).fetchone()
            if row is None:
                raise ReviewError(f"Image {image_id} not found")
            if row["status"] not in allowed_from:
                raise ReviewError(f"Cannot {action} an image that is {row['status']}")
            count = conn.execute("SELECT COUNT(*) AS n FROM annotations WHERE image_id = ?",
                                 (image_id,)).fetchone()["n"]
            conn.execute(
                "UPDATE images SET status = ?, reviewed_by = ?, reviewed_at = ?, review_note = ? WHERE id = ?",
                (new_status, actor, now, note, image_id))
            conn.execute(
                """INSERT INTO annotation_approvals (image_id, action, actor, note, annotation_count, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""", (image_id, action, actor, note, count, now))
            self.db.audit(actor, f"image.{action}", f"image:{image_id}", {"note": note}, conn=conn)
        return new_status

    def approve(self, image_id, actor, note=None):
        # Approve the current annotations. An image with no boxes is a valid
        # background example (teaches the model what is NOT a person/phone).
        return self._decide(image_id, "approve", "approved", ("pending",), actor, note)

    def reject(self, image_id, actor, note=None):
        return self._decide(image_id, "reject", "rejected", ("pending",), actor, note)

    def reopen(self, image_id, actor, note=None):
        return self._decide(image_id, "reopen", "pending", ("approved", "rejected"), actor, note)

    def bulk(self, image_ids, action, actor, note=None):
        fn = {"approve": self.approve, "reject": self.reject, "reopen": self.reopen}.get(action)
        if fn is None:
            raise ReviewError(f"Unknown action {action!r}")
        done, errors = [], {}
        for image_id in image_ids:
            try:
                fn(int(image_id), actor, note)
                done.append(int(image_id))
            except ReviewError as exc:
                errors[int(image_id)] = str(exc)
        return {"done": done, "errors": errors}

    def mark_corrupt(self, image_id, reason="unreadable image"):
        with self.db.connect() as conn:
            conn.execute("UPDATE images SET status = 'corrupt', review_note = ? WHERE id = ?",
                         (reason, image_id))
            self.db.audit("system", "image.corrupt", f"image:{image_id}", {"reason": reason}, conn=conn)

    #  per-camera collection controls 
    def set_camera_settings(self, camera_id, actor, collection_enabled=None,
                            routine_interval=None, max_per_hour=None):
        now = utc_now()
        with self.db.connect() as conn:
            current = conn.execute("SELECT * FROM camera_settings WHERE camera_id = ?",
                                   (camera_id,)).fetchone()
            values = dict(current) if current else {"collection_enabled": 1, "routine_interval": None,
                                                     "max_per_hour": None}
            if collection_enabled is not None:
                values["collection_enabled"] = int(bool(collection_enabled))
            if routine_interval is not None:
                values["routine_interval"] = float(routine_interval) if float(routine_interval) > 0 else None
            if max_per_hour is not None:
                values["max_per_hour"] = int(max_per_hour) if int(max_per_hour) > 0 else None
            conn.execute(
                """INSERT INTO camera_settings (camera_id, collection_enabled, routine_interval, max_per_hour, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(camera_id) DO UPDATE SET collection_enabled = excluded.collection_enabled,
                       routine_interval = excluded.routine_interval, max_per_hour = excluded.max_per_hour,
                       updated_at = excluded.updated_at""",
                (camera_id, values["collection_enabled"], values["routine_interval"],
                 values["max_per_hour"], now))
            self.db.audit(actor, "camera.collection_settings", camera_id, values, conn=conn)
        return values

    def camera_settings(self):
        with self.db.connect() as conn:
            return [row_dict(r) for r in conn.execute("SELECT * FROM camera_settings ORDER BY camera_id")]


def annotation_json(annotations):
    return json.dumps(annotations)
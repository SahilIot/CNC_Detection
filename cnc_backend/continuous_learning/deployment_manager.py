# Responsible for most imp op -> replacing the existing production yolo model with a newly fine tune model only after validation and admin approvals
import os
import shutil
from pathlib import Path
import numpy as np
from .db import utc_now
from .model_registry import RegistryError, sha256


class DeploymentError(RuntimeError):
    pass

# verfiy that model is actually loadable and can perform inference
def verify_model(path, task, phone_class_id=67, sample=None, device="cpu"):
    try:
        from ultralytics import YOLO
        model = YOLO(str(path))
    except Exception as exc:
        raise DeploymentError(f"Model could not be loaded: {exc}") from exc
    expected = "pose" if task == "pose" else "detect"
    if model.task != expected:
        raise DeploymentError(f"{task} model must be a YOLO {expected} model, got task={model.task!r}")
    names = getattr(model, "names", {}) or {}
    if task == "phone" and phone_class_id not in names:
        raise DeploymentError(f"Phone model has no class {phone_class_id} (PHONE_CLASS_ID)")
    if task in ("person", "pose") and str(names.get(0, "")).lower() != "person":
        raise DeploymentError("Class 0 must be 'person'")
    frame = sample if sample is not None else np.full((480, 640, 3), 127, np.uint8)
    try:
        results = model.predict(frame, imgsz=320, device=device, verbose=False)
    except Exception as exc:
        raise DeploymentError(f"Test inference failed: {exc}") from exc
    if not results:
        raise DeploymentError("Test inference returned no result")
    if task == "pose" and results[0].keypoints is None and results[0].boxes is not None and len(results[0].boxes):
        raise DeploymentError("Pose model returned boxes without keypoints")
    return True


class DeploymentManager:
    def __init__(self, db, registry, phone_class_id=67, rollback_enabled=True, verifier=verify_model):
        self.db = db
        self.registry = registry
        self.phone_class_id = phone_class_id
        self.rollback_enabled = rollback_enabled
        self.verifier = verifier
        
        #Checking which model file the detection system should load
    def resolve_model_path(self, task, configured_path):
        production = self.registry.production(task)
        prod_file = self.registry.production_file(task)
        if production and production["version"] > 0 and prod_file.is_file():
            return str(prod_file)
        return str(configured_path)

    def _record(self, conn, task, from_id, to_id, action, actor, status, detail):
        conn.execute("""INSERT INTO deployment_history (task, from_version_id, to_version_id, action, actor, status,
                   detail, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (task, from_id, to_id, action, actor, status, detail, utc_now()))

    def _swap_in(self, task, source, expected_sha):
        target = self.registry.production_file(task)
        tmp = target.with_suffix(".pt.tmp")
        shutil.copy2(source, tmp)
        if sha256(tmp) != expected_sha:
            tmp.unlink(missing_ok=True)
            raise DeploymentError("Copied model does not match its recorded checksum")
        os.replace(tmp, target)
        return target

    def _restore(self, task, previous):
        target = self.registry.production_file(task)
        if previous and previous["version"] > 0:
            archived = self.registry.archive_file(task, previous["version"])
            if archived.is_file():
                shutil.copy2(archived, target.with_suffix(".pt.tmp"))
                os.replace(target.with_suffix(".pt.tmp"), target)
                return
        target.unlink(missing_ok=True)

    def deploy(self, version_id, actor, sample=None):
        if not actor:
            raise DeploymentError("Administrator name is required")
        candidate = self.registry.get(version_id)
        task = candidate["task"]
        if not candidate.get("validation_passed"):
            raise DeploymentError("Only a model that passed validation can be deployed")
        if candidate["status"] != "approved":
            raise DeploymentError("Only an administrator-approved model can be deployed "
                                  f"(this one is {candidate['status']})")
        try:
            path = self.registry.verify_file(candidate)
        except RegistryError as exc:
            raise DeploymentError(str(exc)) from exc
        previous = self.registry.production(task)

        # 1. Verify the candidate before touching production.
        try:
            self.verifier(path, task, self.phone_class_id, sample)
        except DeploymentError as exc:
            with self.db.connect() as conn:
                self._record(conn, task, previous and previous["id"], version_id, "deploy", actor, "failed",
                             f"Verification failed: {exc}")
            raise

        # 2. Preserve the current production model.
        if previous and previous["version"] > 0:
            archived = self.registry.archive_file(task, previous["version"])
            if not archived.is_file():
                shutil.copy2(self.registry.verify_file(previous), archived)

        # 3. Swap in, then verify the production copy; restore on failure.
        try:
            prod_path = self._swap_in(task, path, candidate["sha256"])
            self.verifier(prod_path, task, self.phone_class_id, sample)
        except Exception as exc:
            self._restore(task, previous)
            with self.db.connect() as conn:
                self._record(conn, task, previous and previous["id"], version_id, "auto_restore", actor,
                             "failed", f"Deployment failed and the previous model was restored: {exc}")
            raise DeploymentError(f"Deployment failed, previous model restored: {exc}") from exc

        now = utc_now()
        with self.db.connect() as conn:
            if previous:
                archived_path = (str(self.registry.archive_file(task, previous["version"]))
                                 if previous["version"] > 0 else previous["path"])
                conn.execute("UPDATE model_versions SET status='archived', path=? WHERE id=?",
                             (archived_path, previous["id"]))
            conn.execute(
                "UPDATE model_versions SET status='production', deployed_at=?, previous_version_id=? WHERE id=?",
                (now, previous and previous["id"], version_id))
            self._record(conn, task, previous and previous["id"], version_id, "deploy", actor, "success",
                         str(prod_path))
            self.db.audit(actor, "model.deploy", f"{task}:v{candidate['version']}",
                          {"from": previous and previous["version"]}, conn=conn)
        return self.registry.get(version_id)

    def rollback(self, task, actor, sample=None):
        if not self.rollback_enabled:
            raise DeploymentError("Rollback is disabled (MODEL_ROLLBACK_ENABLED=false)")
        if not actor:
            raise DeploymentError("Administrator name is required")
        current = self.registry.production(task)
        if not current or not current.get("previous_version_id"):
            raise DeploymentError(f"No previous {task} model to roll back to")
        previous = self.registry.get(current["previous_version_id"])
        prev_path = Path(previous["path"])
        if not prev_path.is_file():
            raise DeploymentError(f"Previous model file is missing: {prev_path}")
        self.verifier(prev_path, task, self.phone_class_id, sample)
        if previous["version"] > 0:
            self._swap_in(task, prev_path, previous["sha256"])
        else:
            self.registry.production_file(task).unlink(missing_ok=True)  # back to the .env model
        now = utc_now()
        with self.db.connect() as conn:
            # The rolled-back version keeps its file in candidates/ for audit.
            conn.execute("UPDATE model_versions SET status='archived' WHERE id=?", (current["id"],))
            conn.execute("UPDATE model_versions SET status='production', deployed_at=? WHERE id=?",
                         (now, previous["id"]))
            self._record(conn, task, current["id"], previous["id"], "rollback", actor, "success", str(prev_path))
            self.db.audit(actor, "model.rollback", f"{task}:v{current['version']}->v{previous['version']}",
                          None, conn=conn)
        return self.registry.get(previous["id"])

# responsible for managing different versions of YOLO models
import hashlib
import json
import shutil
from pathlib import Path
from .db import TASKS, row_dict, utc_now

class RegistryError(RuntimeError):
    pass

# Display states shown in the dashboard. Training is a job state (see
# training_jobs); once a model file exists it moves through these:
#   validation -> candidate -> approved -> active -> archived
#                         \-> rejected (failed validation or administrator)
STATE_LABELS = {
    "validation": "Validation", "candidate": "Candidate", "approved": "Approved",
    "rejected": "Rejected", "production": "Active", "archived": "Archived",
}
# func prepare model information for the dashboard
def with_state(version):
    if version is None:
        return None
    status = version["status"]
    if status == "candidate" and version.get("validation_passed") is None:
        state = "validation"
    elif status == "production":
        state = "active"
    else:
        state = status
    version["state"] = state
    # Version 0 is the bundled starting (baseline) model, referenced in place and never modified; v1+ were trained on this computer.
    version["source"] = "baseline" if version.get("version") == 0 else "trained"
    version["state_label"] = STATE_LABELS.get(state if state != "active" else "production", state.title())
    return version


def sha256(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def weights_path(path):
    # TensorRT/ONNX exports cannot be fine-tuned; use the .pt next to them.
    path = Path(path)
    if path.suffix in (".engine", ".onnx"):
        return path.with_suffix(".pt")
    return path

# Main class -> it creates three folders
class ModelRegistry:
    def __init__(self, db, models_dir):
        self.db = db
        self.models_dir = Path(models_dir).resolve()
        for sub in ("production", "candidates", "archive"):
            (self.models_dir / sub).mkdir(parents=True, exist_ok=True)

    #  paths 
    def production_file(self, task):
        return self.models_dir / "production" / f"{task}.pt"

    def candidate_file(self, task, version):
        return self.models_dir / "candidates" / f"{task}_v{version:03d}.pt"

    def archive_file(self, task, version):
        return self.models_dir / "archive" / f"{task}_v{version:03d}.pt"

    # bootstrap 
    def bootstrap(self, configured_paths, actor="system"):
        # Register the .env-configured model of each task as version 0.
        created = []
        for task, configured in configured_paths.items():
            if task not in TASKS or self.versions(task):
                continue
            path = weights_path(configured)
            if not path.is_file():
                continue
            now = utc_now()
            with self.db.connect() as conn:
                cur = conn.execute(
                    """INSERT INTO model_versions (task, version, path, status, sha256, notes, created_at, deployed_at)
                       VALUES (?, 0, ?, 'production', ?, ?, ?, ?)""",
                    (task, str(path), sha256(path), "Initial model from .env configuration", now, now))
                conn.execute(
                    """INSERT INTO deployment_history (task, to_version_id, action, actor, status, detail, created_at)
                       VALUES (?, ?, 'bootstrap', ?, 'success', ?, ?)""",
                    (task, cur.lastrowid, actor, str(path), now))
            created.append(task)
        return created

    # queries 
    def get(self, version_id):
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM model_versions WHERE id = ?", (version_id,)).fetchone()
        if row is None:
            raise RegistryError(f"Model version {version_id} not found")
        return with_state(row_dict(row, ("train_config", "validation")))

    def versions(self, task=None):
        sql, params = "SELECT * FROM model_versions", ()
        if task:
            sql, params = sql + " WHERE task = ?", (task,)
        with self.db.connect() as conn:
            rows = conn.execute(sql + " ORDER BY task, version DESC", params).fetchall()
        return [with_state(row_dict(r, ("train_config", "validation"))) for r in rows]

    def production(self, task):
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_versions WHERE task = ? AND status = 'production'", (task,)).fetchone()
        return with_state(row_dict(row, ("train_config", "validation")))

    def next_version(self, task):
        with self.db.connect() as conn:
            row = conn.execute("SELECT MAX(version) AS v FROM model_versions WHERE task = ?", (task,)).fetchone()
        return (row["v"] if row["v"] is not None else 0) + 1

    def history(self, task=None, limit=100):
        sql, params = "SELECT * FROM deployment_history", []
        if task:
            sql += " WHERE task = ?"
            params.append(task)
        with self.db.connect() as conn:
            return [row_dict(r) for r in conn.execute(sql + " ORDER BY id DESC LIMIT ?", params + [limit])]

    def approvals(self, version_id):
        with self.db.connect() as conn:
            return [row_dict(r) for r in conn.execute(
                "SELECT * FROM model_approvals WHERE model_version_id = ? ORDER BY id DESC", (version_id,))]

    # candidates 
    def register_candidate(self, task, trained_weights, training_job_id=None, dataset_version_id=None,
                           train_config=None, notes=None):
        trained_weights = Path(trained_weights)
        if not trained_weights.is_file():
            raise RegistryError(f"Trained weights not found: {trained_weights}")
        version = self.next_version(task)
        target = self.candidate_file(task, version)
        if target.exists():
            raise RegistryError(f"Refusing to overwrite existing candidate {target}")
        shutil.copy2(trained_weights, target)
        production = self.production(task)
        with self.db.connect() as conn:
            cur = conn.execute(
                """INSERT INTO model_versions (task, version, path, status, sha256, training_job_id,
                       dataset_version_id, train_config, previous_version_id, notes, created_at)
                   VALUES (?, ?, ?, 'candidate', ?, ?, ?, ?, ?, ?, ?)""",
                (task, version, str(target), sha256(target), training_job_id, dataset_version_id,
                 json.dumps(train_config or {}), production["id"] if production else None, notes, utc_now()))
            version_id = cur.lastrowid
            self.db.audit("system", "model.candidate", f"{task}:v{version}",
                          {"job": training_job_id, "dataset": dataset_version_id}, conn=conn)
        return self.get(version_id)

# Saving validation results .
    def set_validation(self, version_id, report, passed, report_path=None):

        version = self.get(version_id)
        with self.db.connect() as conn:
            conn.execute(
                """UPDATE model_versions SET validation = ?, validation_passed = ?, validation_report_path = ?
                   WHERE id = ?""",
                (json.dumps(report, default=str), None if passed is None else int(bool(passed)),
                 str(report_path) if report_path else None, version_id))
            if passed is False and version["status"] == "candidate":
                failed = [c.get("name") for c in (report or {}).get("checks", []) if not c.get("passed")]
                reason = "Failed validation: " + (", ".join(failed) if failed else "thresholds not met")
                conn.execute("UPDATE model_versions SET status='rejected' WHERE id=?", (version_id,))
                conn.execute("INSERT INTO model_approvals (model_version_id, action, actor, reason, created_at) "
                             "VALUES (?, 'reject', 'system', ?, ?)", (version_id, reason, utc_now()))
                self.db.audit("system", "model.reject", f"{version['task']}:v{version['version']}",
                              {"reason": reason}, conn=conn)
        return self.get(version_id)

    def approve(self, version_id, actor, reason=None):
        # Administrator approval of a validated candidate. Does not deploy anything.
        if not actor:
            raise RegistryError("Administrator name is required")
        version = self.get(version_id)
        if version["validation_passed"] == 0:
            raise RegistryError("This model failed validation and cannot be approved")
        if version["status"] != "candidate":
            raise RegistryError(f"Only candidates can be approved (this one is {version['state_label']})")
        if version["validation_passed"] is None:
            raise RegistryError("Candidate has not been validated yet")
        self.verify_file(version)
        now = utc_now()
        with self.db.connect() as conn:
            conn.execute("UPDATE model_versions SET status='approved', approved_by=?, approved_at=? WHERE id=?",
                         (actor, now, version_id))
            conn.execute("INSERT INTO model_approvals (model_version_id, action, actor, reason, created_at) "
                         "VALUES (?, 'approve', ?, ?, ?)", (version_id, actor, reason, now))
            self.db.audit(actor, "model.approve", f"{version['task']}:v{version['version']}",
                          {"reason": reason}, conn=conn)
        return self.get(version_id)

    def reject(self, version_id, actor, reason=None):
        if not actor:
            raise RegistryError("Administrator name is required")
        version = self.get(version_id)
        if version["status"] not in ("candidate", "approved"):
            raise RegistryError(f"Cannot reject a model that is {version['status']}")
        now = utc_now()
        with self.db.connect() as conn:
            conn.execute("UPDATE model_versions SET status='rejected' WHERE id=?", (version_id,))
            conn.execute("INSERT INTO model_approvals (model_version_id, action, actor, reason, created_at) "
                         "VALUES (?, 'reject', ?, ?, ?)", (version_id, actor, reason, now))
            self.db.audit(actor, "model.reject", f"{version['task']}:v{version['version']}",
                          {"reason": reason}, conn=conn)
        return self.get(version_id)

    def verify_file(self, version):
        path = Path(version["path"])
        if not path.is_file():
            raise RegistryError(f"Model file is missing: {path}")
        if version.get("sha256") and sha256(path) != version["sha256"]:
            raise RegistryError(f"Model file checksum mismatch: {path}")
        return path

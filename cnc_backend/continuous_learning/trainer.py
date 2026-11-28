# Most IMP -> manages complete lifecycle of a fine-tuning job
import json
import logging
import os
import signal
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from . import hardware
from .db import TASKS, row_dict, utc_now
from .model_registry import weights_path

logger = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parents[1]
STOP_GRACE_SECONDS = 600


class TrainingError(RuntimeError):
    pass


def _is_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    try:  # zombie processes count as dead
        with open(f"/proc/{int(pid)}/stat") as fh:
            return fh.read().split()[2] != "Z"
    except OSError:
        return True

# Main training manager 
class Trainer:
    def __init__(self, db, cfg, storage_dir, registry, datasets, root_arg=None):
        self.db = db
        self.cfg = cfg
        self.runs_dir = Path(storage_dir).resolve() / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        self.datasets = datasets
        self.root_arg = root_arg
        self._procs = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.last_scheduler_note = None

    # job records 
    def get(self, job_id):
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise TrainingError(f"Training job {job_id} not found")
        return row_dict(row, ("config", "progress"))

    def list(self, limit=50):
        with self.db.connect() as conn:
            return [row_dict(r, ("config", "progress")) for r in conn.execute(
                "SELECT * FROM training_jobs ORDER BY id DESC LIMIT ?", (limit,))]

    def update_job(self, job_id, **fields):
        if not fields:
            return
        for key in ("config", "progress"):
            if key in fields and not isinstance(fields[key], str):
                fields[key] = json.dumps(fields[key], default=str)
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self.db.connect() as conn:
            conn.execute(f"UPDATE training_jobs SET {cols} WHERE id = ?", list(fields.values()) + [job_id])

    def add_metrics(self, job_id, epoch, metrics):
        with self.db.connect() as conn:
            conn.execute("INSERT INTO training_metrics (job_id, epoch, metrics, created_at) VALUES (?, ?, ?, ?)",
                         (job_id, epoch, json.dumps(metrics), utc_now()))

    def metrics(self, job_id):
        with self.db.connect() as conn:
            return [row_dict(r, ("metrics",)) for r in conn.execute(
                "SELECT epoch, metrics, created_at FROM training_metrics WHERE job_id = ? ORDER BY epoch", (job_id,))]

    def log_tail(self, job_id, lines=200):
        job = self.get(job_id)
        log = Path(job["run_dir"] or "") / "train.log"
        if not log.is_file():
            return ""
        with open(log, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 64 * 1024))
            text = fh.read().decode(errors="replace")
        # Ultralytics progress bars use carriage returns; keep the last state of each line.
        cleaned = [part.split("\r")[-1] for part in text.split("\n")]
        return "\n".join(cleaned[-lines:])

    #  creating jobs 
    def base_model(self, task, configured_paths):
        production = self.registry.production(task)
        path = weights_path(production["path"]) if production else weights_path(configured_paths[task])
        if not Path(path).is_file():
            raise TrainingError(f"No {task} model file to fine-tune from ({path}). Set the model path in .env.")
        return str(path)

    def create_job(self, task, actor, configured_paths, dataset_version_id=None, epochs=None, batch=None,
                   imgsz=None, workers=None, device=None, half=None, run_after=None):
        cfg = self.cfg
        if not cfg.continuous_training_enabled:
            raise TrainingError("Training is disabled (CONTINUOUS_TRAINING_ENABLED=false)")
        if task not in TASKS:
            raise TrainingError(f"Unknown task {task!r}")
        if not actor:
            raise TrainingError("Administrator name is required")
        dataset = (self.datasets.get(dataset_version_id) if dataset_version_id
                   else self.datasets.latest(task))
        if dataset is None:
            raise TrainingError(f"Build a {task} dataset version first")
        if dataset["task"] != task:
            raise TrainingError("Dataset version belongs to a different task")
        if run_after:
            try:
                parsed = datetime.fromisoformat(run_after)
            except ValueError as exc:
                raise TrainingError("run_after must be an ISO date/time") from exc
            if parsed.tzinfo is None:
                parsed = parsed.astimezone()  # interpret as server-local time
            run_after = parsed.astimezone(timezone.utc).isoformat(timespec="seconds")
        job_cfg = {
            "epochs": int(epochs or cfg.training_epochs),
            "batch": batch if batch not in (None, "") else cfg.training_batch_size,
            "imgsz": int(imgsz or cfg.training_image_size),
            "workers": workers if workers not in (None, "") else cfg.training_workers,
            "device": device or cfg.training_device,
            "half": cfg.training_half if half is None else bool(half),
            "patience": cfg.training_patience,
            "gpu_memory_fraction": cfg.training_gpu_memory_fraction,
        }
        if str(job_cfg["batch"]) != "auto":
            job_cfg["batch"] = max(1, int(job_cfg["batch"]))
        base = self.base_model(task, configured_paths)
        with self.db.connect() as conn:
            cur = conn.execute(
                """INSERT INTO training_jobs (task, status, dataset_version_id, base_model_path, config,
                       run_after, created_by, created_at) VALUES (?, 'queued', ?, ?, ?, ?, ?, ?)""",
                (task, dataset["id"], base, json.dumps(job_cfg), run_after, actor, utc_now()))
            job_id = cur.lastrowid
            run_dir = self.runs_dir / task / f"job_{job_id:04d}"
            conn.execute("UPDATE training_jobs SET run_dir = ? WHERE id = ?", (str(run_dir), job_id))
            self.db.audit(actor, "training.create", f"job:{job_id}",
                          dict(job_cfg, task=task, dataset=dataset["version"], run_after=run_after), conn=conn)
        return self.get(job_id)

    def cancel(self, job_id, actor):
        job = self.get(job_id)
        if job["status"] != "queued":
            raise TrainingError("Only queued jobs can be cancelled; use stop for running jobs")
        self.update_job(job_id, status="stopped", finished_at=utc_now(), error="Cancelled before start")
        self.db.audit(actor, "training.cancel", f"job:{job_id}")

    def stop(self, job_id, actor):
        job = self.get(job_id)
        if job["status"] != "running":
            raise TrainingError("Job is not running")
        run_dir = Path(job["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "STOP").touch()
        self.db.audit(actor, "training.stop", f"job:{job_id}")
        return {"requested": True, "detail": "Training will stop at the end of the current epoch"}

    def resume(self, job_id, actor):
        job = self.get(job_id)
        if job["status"] not in ("interrupted", "failed"):
            raise TrainingError("Only interrupted or failed jobs can be resumed")
        last = Path(job["run_dir"]) / "train" / "weights" / "last.pt"
        if not last.is_file():
            raise TrainingError("No checkpoint (last.pt) to resume from; start a new job instead")
        self.update_job(job_id, status="queued", error=None, finished_at=None, pid=None,
                        resume_count=(job["resume_count"] or 0) + 1)
        self.db.audit(actor, "training.resume", f"job:{job_id}")
        return self.get(job_id)

    #  running 
    def running_job(self):
        with self.db.connect() as conn:
            row = conn.execute("SELECT id FROM training_jobs WHERE status = 'running' LIMIT 1").fetchone()
        return self.get(row["id"]) if row else None

    def recover(self):
        with self.db.connect() as conn:
            rows = conn.execute("SELECT id, pid FROM training_jobs WHERE status = 'running'").fetchall()
        recovered = []
        for row in rows:
            with self._lock:
                proc = self._procs.get(row["id"])
            alive = proc.poll() is None if proc else _is_alive(row["pid"])
            if not alive:
                self.update_job(row["id"], status="interrupted", finished_at=utc_now(),
                                error="Training process ended unexpectedly; resume to continue from the last checkpoint")
                recovered.append(row["id"])
        return recovered

    def _reap(self):
        with self._lock:
            finished = [(jid, p) for jid, p in self._procs.items() if p.poll() is not None]
            for jid, _ in finished:
                self._procs.pop(jid, None)
        for jid, proc in finished:
            job = self.get(jid)
            if job["status"] in ("running", "queued"):
                # Process exited without recording a final state.
                self.update_job(jid, status="failed" if proc.returncode else "interrupted",
                                finished_at=utc_now(), error=f"Training process exited with code {proc.returncode}")

    def _enforce_stop_grace(self):
        job = self.running_job()
        if not job:
            return
        flag = Path(job["run_dir"]) / "STOP"
        if flag.exists():
            age = datetime.now().timestamp() - flag.stat().st_mtime
            if age > STOP_GRACE_SECONDS and _is_alive(job["pid"]):
                os.kill(int(job["pid"]), signal.SIGKILL)
                self.update_job(job["id"], status="stopped", finished_at=utc_now(),
                                error="Stopped by administrator (forced after grace period)")

    def next_ready_job(self):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.db.connect() as conn:
            row = conn.execute("""SELECT id FROM training_jobs WHERE status = 'queued' AND (run_after IS NULL OR run_after <= ?)
                   ORDER BY COALESCE(run_after, created_at), id LIMIT 1""", (now,)).fetchone()
        return self.get(row["id"]) if row else None

    def launch(self, job):
        run_dir = Path(job["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "STOP").unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "continuous_learning.train_job", "--job-id", str(job["id"])]
        if self.root_arg:
            cmd += ["--root", str(self.root_arg)]
        log = open(run_dir / "train.log", "ab")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        # Lower CPU priority so camera threads keep their share of the CPU.
        preexec = (lambda: os.nice(10)) if hasattr(os, "nice") else None
        proc = subprocess.Popen(cmd, cwd=str(BACKEND_DIR), stdout=log, stderr=subprocess.STDOUT, env=env,
                                preexec_fn=preexec, start_new_session=True)
        log.close()
        with self._lock:
            self._procs[job["id"]] = proc
        self.update_job(job["id"], status="running", pid=proc.pid, started_at=job.get("started_at") or utc_now())
        return proc

    def tick(self):
        self._reap()
        self.recover()
        self._enforce_stop_grace()
        if self.running_job():
            return None
        job = self.next_ready_job()
        if not job:
            self.last_scheduler_note = None
            return None
        device, _ = hardware.resolve_device(job["config"].get("device", "auto"))
        if device != "cpu":
            mem = hardware.gpu_memory(device)
            if mem and mem[0] < self.cfg.training_min_free_gpu_mb:
                self.last_scheduler_note = (f"Waiting for GPU memory: {mem[0]} MB free, "
                                            f"{self.cfg.training_min_free_gpu_mb} MB required")
                return None
        self.last_scheduler_note = None
        logger.info("Starting training job %s (%s)", job["id"], job["task"])
        return self.launch(job)

    def start_scheduler(self, interval=10):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def loop():
            while not self._stop.wait(interval):
                try:
                    self.tick()
                except Exception:
                    logger.exception("Training scheduler error")
        self.recover()
        self._thread = threading.Thread(target=loop, name="training-scheduler", daemon=True)
        self._thread.start()

    def stop_scheduler(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

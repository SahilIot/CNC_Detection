"""Phase 4/5: real training runs in a separate process, interruption, resume,
stop, OOM handling and validation against production.

These use tiny untrained YOLO models and 64-px images on CPU so they finish
in about a minute; they exercise the same code path as real training.
"""
import os
import signal
import time
from types import SimpleNamespace

import pytest

from conftest import config_namespace
from continuous_learning import train_job
from continuous_learning.dataset_manager import COCO_NAMES
from continuous_learning.services import build_services
from continuous_learning.trainer import TrainingError
from helpers import seed_sessions

TIMEOUT = 600


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory):
    from ultralytics import YOLO
    folder = tmp_path_factory.mktemp("tiny_models")
    det = YOLO("yolo11n.yaml")
    det.model.names = dict(enumerate(COCO_NAMES))
    det.save(str(folder / "yolo11n_det.pt"))
    pose = YOLO("yolo11n-pose.yaml")
    pose.model.names = {0: "person"}
    pose.save(str(folder / "yolo11n_pose.pt"))
    return folder


@pytest.fixture
def services(tmp_path, tiny_models):
    cfg = config_namespace(
        model_path=str(tiny_models / "yolo11n_det.pt"),
        phone_model_path=str(tiny_models / "yolo11n_det.pt"),
        head_pose_model_path=str(tiny_models / "yolo11n_pose.pt"),
        continuous_training_enabled=True, training_min_free_gpu_mb=0,
    )
    root = tmp_path / "root"
    svc = build_services(cfg, root=root, start_threads=False)
    seed_sessions(svc.db, svc.storage, sessions=12, per_session=2)
    return svc


def wait_for(trainer, job_id, statuses, timeout=TIMEOUT, predicate=None):
    deadline = time.time() + timeout
    while time.time() < deadline:
        trainer._reap()
        job = trainer.get(job_id)
        if job["status"] in statuses and (predicate is None or predicate(job)):
            return job
        time.sleep(0.5)
    raise AssertionError(f"job {job_id} stuck in {trainer.get(job_id)['status']}:\n{trainer.log_tail(job_id)}")


def small_job(svc, task, epochs=1, **kw):
    svc.datasets.build(task, "admin")
    return svc.trainer.create_job(task, "admin", {
        "person": svc.cfg.model_path, "phone": svc.cfg.phone_model_path, "pose": svc.cfg.head_pose_model_path},
        epochs=epochs, batch=2, imgsz=64, workers=0, device="cpu", half=False, **kw)


@pytest.mark.parametrize("task", ["phone", "pose"])
def test_training_produces_validated_candidate_without_touching_production(services, task):
    svc = services
    prod_before = svc.registry.production(task)
    job = small_job(svc, task)
    svc.trainer.launch(job)
    done = wait_for(svc.trainer, job["id"], {"completed", "failed"})
    assert done["status"] == "completed", svc.trainer.log_tail(job["id"])
    cand = svc.registry.get(done["candidate_version_id"])
    assert cand["status"] == "candidate" and cand["validation_passed"] is not None
    report = cand["validation"]
    for role in ("candidate", "production"):
        assert {"precision", "recall", "map50", "map50_95"} <= set(report[role]["primary"])
        assert report[role]["speed"]["latency_ms"] > 0
    if task == "pose":
        assert "pose" in report["candidate"]
    assert report["checks"] and any(k.startswith("camera:") for k in report["subsets"])
    errors = report["candidate"]["errors"]
    assert errors is not None and {"false_positives", "false_negatives"} <= set(errors)
    assert os.path.isfile(cand["validation_report_path"])
    assert svc.registry.production(task)["id"] == prod_before["id"]  # never auto-deployed
    assert not svc.registry.production_file(task).exists()
    assert svc.trainer.metrics(job["id"])  # per-epoch history recorded


def test_interrupted_training_resumes_from_checkpoint(services):
    svc = services
    job = small_job(svc, "phone", epochs=4)
    proc = svc.trainer.launch(job)
    wait_for(svc.trainer, job["id"], {"running"}, predicate=lambda j: (j["progress"] or {}).get("epoch", 0) >= 1)
    os.killpg(proc.pid, signal.SIGKILL)  # simulate power loss / crash
    proc.wait()
    with svc.trainer._lock:
        svc.trainer._procs.clear()  # as after a backend restart
    assert job["id"] in svc.trainer.recover()
    assert svc.trainer.get(job["id"])["status"] == "interrupted"
    svc.trainer.resume(job["id"], "admin")
    assert svc.trainer.next_ready_job()["id"] == job["id"]
    svc.trainer.tick()  # scheduler starts it
    done = wait_for(svc.trainer, job["id"], {"completed", "failed"})
    assert done["status"] == "completed", svc.trainer.log_tail(job["id"])
    assert done["resume_count"] == 1


def test_stop_ends_cleanly_without_candidate(services):
    svc = services
    job = small_job(svc, "phone", epochs=50)
    svc.trainer.launch(job)
    wait_for(svc.trainer, job["id"], {"running"}, predicate=lambda j: (j["progress"] or {}).get("epoch", 0) >= 1)
    svc.trainer.stop(job["id"], "admin")
    done = wait_for(svc.trainer, job["id"], {"stopped", "completed", "failed"})
    assert done["status"] == "stopped", svc.trainer.log_tail(job["id"])
    assert done["candidate_version_id"] is None
    assert (done["progress"] or {}).get("epoch", 0) < 50


def test_scheduling_and_one_job_at_a_time(services):
    svc = services
    later = small_job(svc, "phone", run_after="2999-01-01T02:00")
    assert svc.trainer.next_ready_job() is None  # scheduled for the future
    now_job = small_job(svc, "phone")
    assert svc.trainer.next_ready_job()["id"] == now_job["id"]
    svc.trainer.update_job(now_job["id"], status="running", pid=os.getpid())
    assert svc.trainer.tick() is None  # another job already running
    svc.trainer.update_job(now_job["id"], status="stopped")
    svc.trainer.cancel(later["id"], "admin")
    with pytest.raises(TrainingError):
        svc.trainer.cancel(later["id"], "admin")


def test_job_validation_errors(services):
    svc = services
    paths = {"person": svc.cfg.model_path, "phone": svc.cfg.phone_model_path, "pose": svc.cfg.head_pose_model_path}
    with pytest.raises(TrainingError, match="dataset"):
        svc.trainer.create_job("pose", "admin", paths)  # no dataset built yet
    svc.cfg.continuous_training_enabled = False
    with pytest.raises(TrainingError, match="disabled"):
        svc.trainer.create_job("phone", "admin", paths)


def test_oom_retries_with_smaller_batch(services, monkeypatch, tmp_path):
    """Simulate CUDA OOM in-process: batch is halved until training fits."""
    svc = services
    import torch
    import ultralytics
    from continuous_learning import hardware
    svc.datasets.build("phone", "admin")
    job = svc.trainer.create_job("phone", "admin", {"person": svc.cfg.model_path, "phone": svc.cfg.phone_model_path,
                                                    "pose": svc.cfg.head_pose_model_path},
                                 epochs=1, batch=8, imgsz=64, workers=0, device="0", half=True)
    attempts = []

    class FakeYOLO:
        def __init__(self, path):
            self.path = path

        def add_callback(self, *a):
            pass

        def train(self, **kw):
            attempts.append(kw["batch"])
            if kw["batch"] > 2:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
            weights = tmp_path / "runs_fake" / "best.pt"
            weights.parent.mkdir(parents=True, exist_ok=True)
            weights.write_bytes(b"fake")
            out = os.path.join(kw["project"], "train", "weights")
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "best.pt"), "wb") as fh:
                fh.write(b"fake-weights")

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(hardware, "resolve_device", lambda s="auto": (0, None))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *a: 0)
    svc.validator = SimpleNamespace(compare=lambda *a, **k: {"passed": False, "checks": []})
    train_job.run_job(svc, job["id"])
    assert attempts == [8, 4, 2]
    done = svc.trainer.get(job["id"])
    assert done["status"] == "completed" and done["progress"]["oom_retries"] == 2
    assert svc.registry.get(done["candidate_version_id"])["train_config"]["batch"] == 2


def test_is_oom():
    assert train_job.is_oom(RuntimeError("CUDA error: out of memory"))
    assert not train_job.is_oom(RuntimeError("shape mismatch"))


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="no CUDA GPU on this machine")
def test_gpu_training_with_auto_batch_and_amp(services):
    """Real GPU run: device/batch auto-detected, mixed precision on."""
    svc = services
    svc.datasets.build("phone", "admin")
    job = svc.trainer.create_job("phone", "admin", {"person": svc.cfg.model_path, "phone": svc.cfg.phone_model_path,
                                                    "pose": svc.cfg.head_pose_model_path},
                                 epochs=1, imgsz=64, workers=0)  # device/batch/half from defaults: auto
    svc.trainer.launch(job)
    done = wait_for(svc.trainer, job["id"], {"completed", "failed"})
    assert done["status"] == "completed", svc.trainer.log_tail(job["id"])
    progress = done["progress"]
    assert progress["device"] == "0" and progress["amp"] is True and progress["batch"] >= 1

# Fastapi router for your continous learning router
import logging
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import hardware, retention
from .annotation_manager import ReviewError
from .dataset_manager import DatasetError
from .db import TASKS
from .deployment_manager import DeploymentError
from .image_filter import load_image
from .model_registry import RegistryError
from .services import configured_model_paths, make_pre_annotator
from .trainer import TrainingError

logger = logging.getLogger(__name__)

# API can receive a note , optional
class Note(BaseModel):
    note: str | None = None


class AnnotationsIn(BaseModel):
    annotations: list[dict[str, Any]]


class BulkIn(BaseModel):
    image_ids: list[int] = Field(min_length=1, max_length=500)
    action: str
    note: str | None = None


class ReannotateIn(BaseModel):
    tasks: list[str] = Field(default_factory=lambda: list(TASKS))


class CameraSettingsIn(BaseModel):
    collection_enabled: bool | None = None
    routine_interval: float | None = None
    max_per_hour: int | None = None


class DatasetIn(BaseModel):
    task: str
    notes: str | None = None

# Defines the settings for fine tuning an existing model.
class TrainingIn(BaseModel):
    task: str
    dataset_version_id: int | None = None
    epochs: int | None = Field(default=None, ge=1, le=1000)
    batch: str | None = None
    imgsz: int | None = Field(default=None, ge=32, le=2048)
    workers: str | None = None
    device: str | None = None
    half: bool | None = None
    run_after: str | None = None


class ApproveIn(BaseModel):
    reason: str | None = None


class DeployIn(BaseModel):
    apply_to_running_cameras: bool = True


ERRORS = (ReviewError, DatasetError, TrainingError, RegistryError, DeploymentError)

# Creates the continuous learning API group
def create_router(services, reload_live_models=None):
    router = APIRouter(prefix="/learning", tags=["continuous-learning"])

    def admin(x_admin_user: str = Header(default="")):
        return (x_admin_user or "").strip()[:80]

    def require_actor(actor: str = Depends(admin)):
        if not actor:
            raise HTTPException(400, "Enter your name in the AI Model Management page; it is recorded in the audit log for this action")
        return actor

    def guard(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ERRORS as exc:
            raise HTTPException(400, str(exc)) from exc

    # -- overview 
    @router.get("/overview")
    def overview(_: str = Depends(admin)):
        collection = services.collector.overview() if services.collector else {"enabled": False}
        return {
            "collection": collection,
            "datasets": services.datasets.overview(),
            "production": {t: services.registry.production(t) for t in TASKS},
            "training": services.trainer.running_job(),
            "scheduler_note": services.trainer.last_scheduler_note,
            "settings": {
                "image_collection_enabled": services.cfg.image_collection_enabled,
                "routine_sample_interval": services.cfg.routine_sample_interval,
                "max_images_per_camera_per_hour": services.cfg.max_images_per_camera_per_hour,
                "continuous_training_enabled": services.cfg.continuous_training_enabled,
                "auto_deploy_enabled": False, "model_approval_required": True,
                "human_approval_required": True,
            },
        }

    @router.get("/hardware")
    def hardware_info(_: str = Depends(admin)):
        device, note = hardware.resolve_device(services.cfg.training_device)
        return {"training_device": str(device), "note": note, **hardware.gpu_stats()}

    # -- images & review 
    @router.get("/images")
    def images(status: str | None = None, camera_id: str | None = None, date_from: str | None = None,
               date_to: str | None = None, reason: str | None = None, task: str | None = None,
               limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0), _: str = Depends(admin)):
        return services.annotations.list_images(status, camera_id, date_from, date_to, reason, task, limit, offset)

    @router.get("/images/{image_id}")
    def image(image_id: int, _: str = Depends(admin)):
        return guard(services.annotations.get_image, image_id)

    @router.get("/images/{image_id}/file")
    def image_file(image_id: int, _: str = Depends(admin)):
        path = guard(services.annotations.image_path, image_id)
        if not path.is_file() or load_image(path) is None:
            services.annotations.mark_corrupt(image_id, "file missing or unreadable")
            raise HTTPException(410, "Image file is missing or corrupt; it was marked as corrupt")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})

    @router.put("/images/{image_id}/annotations")
    def save_annotations(image_id: int, body: AnnotationsIn, actor: str = Depends(require_actor)):
        return guard(services.annotations.save_annotations, image_id, body.annotations, actor)

    @router.post("/images/{image_id}/{action}")
    def decide(image_id: int, action: str, body: Note, actor: str = Depends(require_actor)):
        fn = {"approve": services.annotations.approve, "reject": services.annotations.reject,
              "reopen": services.annotations.reopen}.get(action)
        if fn is None:
            raise HTTPException(404, "Unknown action")
        guard(fn, image_id, actor, body.note)
        return guard(services.annotations.get_image, image_id)

    @router.post("/images-bulk")
    def bulk(body: BulkIn, actor: str = Depends(require_actor)):
        return guard(services.annotations.bulk, body.image_ids, body.action, actor, body.note)

    @router.post("/images/{image_id}/reannotate/run")
    def reannotate(image_id: int, body: ReannotateIn, actor: str = Depends(require_actor)):
        tasks = [t for t in body.tasks if t in TASKS]
        path = guard(services.annotations.image_path, image_id)
        frame = load_image(path)
        if frame is None:
            services.annotations.mark_corrupt(image_id)
            raise HTTPException(410, "Image is unreadable")
        if services.pre_annotator is None:
            services.pre_annotator = make_pre_annotator(services)
        suggestions = services.pre_annotator.annotate(frame, tasks)
        return guard(services.annotations.replace_model_suggestions, image_id, suggestions, tasks, actor)

    # -- per-camera controls 
    @router.get("/cameras")
    def cameras(_: str = Depends(admin)):
        return services.annotations.camera_settings()

    @router.post("/cameras/{camera_id}")
    def camera_settings(camera_id: str, body: CameraSettingsIn, actor: str = Depends(require_actor)):
        result = services.annotations.set_camera_settings(
            camera_id, actor, body.collection_enabled, body.routine_interval, body.max_per_hour)
        if services.collector:
            services.collector.invalidate_camera_settings()
        return result

    # -- datasets 
    @router.get("/datasets")
    def datasets(_: str = Depends(admin)):
        return services.datasets.overview()

    @router.post("/datasets")
    def build_dataset(body: DatasetIn, actor: str = Depends(require_actor)):
        return guard(services.datasets.build, body.task, actor, body.notes)

    @router.get("/datasets/{dataset_id}/export")
    def export_dataset(dataset_id: int, actor: str = Depends(require_actor)):
        archive = guard(services.datasets.export, dataset_id)
        services.db.audit(actor, "dataset.export", f"dataset:{dataset_id}")
        return FileResponse(archive, media_type="application/zip", filename=archive.name)

    # -- training 
    @router.get("/training")
    def training(_: str = Depends(admin)):
        return {"jobs": services.trainer.list(), "running": services.trainer.running_job(),
                "scheduler_note": services.trainer.last_scheduler_note}

    @router.get("/training/{job_id}")
    def training_job(job_id: int, _: str = Depends(admin)):
        job = guard(services.trainer.get, job_id)
        job["metrics"] = services.trainer.metrics(job_id)
        job["log"] = services.trainer.log_tail(job_id, 120)
        return job

    @router.post("/training")
    def create_training(body: TrainingIn, actor: str = Depends(require_actor)):
        return guard(services.trainer.create_job, body.task, actor, configured_model_paths(services.cfg),
                     body.dataset_version_id, body.epochs, body.batch, body.imgsz, body.workers,
                     body.device, body.half, body.run_after)

    @router.post("/training/{job_id}/{action}")
    def training_action(job_id: int, action: str, actor: str = Depends(require_actor)):
        fn = {"stop": services.trainer.stop, "cancel": services.trainer.cancel,
              "resume": services.trainer.resume}.get(action)
        if fn is None:
            raise HTTPException(404, "Unknown action")
        return guard(fn, job_id, actor) or {"ok": True}

    # -- models & deployment 
    @router.get("/models")
    def models(_: str = Depends(admin)):
        return {"versions": services.registry.versions(),
                "production": {t: services.registry.production(t) for t in TASKS},
                "history": services.registry.history(limit=100),
                "rollback_enabled": services.deployments.rollback_enabled}

    @router.get("/models/{version_id}")
    def model(version_id: int, _: str = Depends(admin)):
        version = guard(services.registry.get, version_id)
        version["approvals"] = services.registry.approvals(version_id)
        if version.get("previous_version_id"):
            version["previous"] = services.registry.get(version["previous_version_id"])
        return version

    @router.post("/models/{version_id}/approve")
    def approve_model(version_id: int, body: ApproveIn, actor: str = Depends(require_actor)):
        return guard(services.registry.approve, version_id, actor, body.reason)

    @router.post("/models/{version_id}/reject")
    def reject_model(version_id: int, body: ApproveIn, actor: str = Depends(require_actor)):
        return guard(services.registry.reject, version_id, actor, body.reason)

    @router.post("/models/{version_id}/deploy")
    def deploy_model(version_id: int, body: DeployIn, actor: str = Depends(require_actor)):
        deployed = guard(services.deployments.deploy, version_id, actor)
        live = None
        if body.apply_to_running_cameras and reload_live_models:
            live = reload_live_models(deployed["task"])
        if services.pre_annotator is not None:
            services.pre_annotator = None  # reload lazily with the new model
        return {"deployed": deployed, "live_reload": live}

    @router.post("/models/rollback/{task}")
    def rollback(task: str, body: DeployIn, actor: str = Depends(require_actor)):
        restored = guard(services.deployments.rollback, task, actor)
        live = reload_live_models(task) if (body.apply_to_running_cameras and reload_live_models) else None
        services.pre_annotator = None
        return {"restored": restored, "live_reload": live}

    # -- audit / maintenance 
    @router.get("/audit")
    def audit(limit: int = Query(200, ge=1, le=1000), _: str = Depends(admin)):
        return services.db.audit_entries(limit)

    @router.post("/retention/run")
    def run_retention(actor: str = Depends(require_actor)):
        return retention.cleanup(services.db, services.storage, services.cfg, actor=actor)

    return router

# Central connection point for all continuous-learning components.
from pathlib import Path
from types import SimpleNamespace
from . import hardware
from .annotation_manager import AnnotationManager
from .collector import Collector
from .dataset_manager import DatasetManager
from .db import LearningDB
from .deployment_manager import DeploymentManager
from .model_registry import ModelRegistry
from .trainer import Trainer
from .validator import Validator


def configured_model_paths(cfg):
    return {"person": cfg.model_path, "phone": cfg.phone_model_path, "pose": cfg.head_pose_model_path}

# Created and conects the components required by your continuous learning system.
def build_services(cfg, root=None, start_threads=True):
    if root:
        storage = Path(root).resolve()
        models_dir = storage / "models"
    else:
        storage = Path(cfg.learning_dir).resolve()
        models_dir = Path(getattr(cfg, "learning_models_dir", cfg.models_dir)).resolve()
    storage.mkdir(parents=True, exist_ok=True)
    db = LearningDB(storage / "learning.sqlite3")
    registry = ModelRegistry(db, models_dir)
    registry.bootstrap(configured_model_paths(cfg))
    datasets = DatasetManager(db, storage, cfg)
    services = SimpleNamespace(
        cfg=cfg, db=db, storage=storage, registry=registry, datasets=datasets,
        annotations=AnnotationManager(db, storage, cfg.phone_class_id),
        deployments=DeploymentManager(db, registry, cfg.phone_class_id, cfg.model_rollback_enabled),
        validator=Validator(db, cfg),
        trainer=Trainer(db, cfg, storage, registry, datasets, root_arg=root),
        collector=None, pre_annotator=None,
    )
    if start_threads:
        versions = {}
        for task in ("person", "phone", "pose"):
            production = registry.production(task)
            versions[task] = f"v{production['version']}" if production else None
        services.collector = Collector(db, cfg, storage, model_versions=versions)
        services.collector.start()
        services.trainer.start_scheduler()
    return services

# AI annotation suggestions
def make_pre_annotator(services):
    from .pre_annotator import PreAnnotator
    cfg = services.cfg
    device, _ = hardware.resolve_device("auto")
    paths = {task: services.deployments.resolve_model_path(task, path)
             for task, path in configured_model_paths(cfg).items()}
    # Engines are fixed-size; the pre-annotator uses the .pt weights.
    from .model_registry import weights_path
    paths = {task: str(weights_path(p)) for task, p in paths.items()}
    return PreAnnotator(paths, device, device != "cpu", cfg.phone_class_id, cfg.head_pose_keypoint_confidence,
                        person_conf=min(0.25, cfg.person_confidence), phone_conf=min(0.25, cfg.phone_confidence),
                        image_size=cfg.head_pose_image_size)

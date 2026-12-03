import os
from pathlib import Path
from dotenv import load_dotenv

project_root = Path(__file__).resolve().parent
load_dotenv(project_root.parent / ".env")
load_dotenv(project_root / ".env", override=True)

data_dir = project_root / "data"
videos_dir = data_dir / "videos"
models_dir = project_root / "models"
outputs_dir = data_dir / "outputs"

for folder in (videos_dir, models_dir, outputs_dir):
    folder.mkdir(parents=True, exist_ok=True)

def resolve_path(value, default):
    raw = os.getenv(value, default)
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path

    return project_root / path

model_path = resolve_path("MODEL_PATH",str(models_dir / "yolo11n.pt"))
phone_model_path = resolve_path("PHONE_MODEL_PATH",str(models_dir / "yolo12n.pt"),)

head_pose_model_path = resolve_path("HEAD_POSE_MODEL_PATH",str(models_dir / "yolo11n-pose.pt"),)

def resolve_camera_source(value):
    value = value.strip()
    if not value:
        return ""
    # Preserve network URLs without converting them into Path objects.
    if value.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return value
    # Resolve local video paths.
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str(project_root / path)

cameras = {}

for index in range(1, 5):
    key = f"CAMERA_{index:02d}"
    value = os.getenv(key, "").strip()
    if value:
        source = resolve_camera_source(value)
        cameras[f"camera_{index:02d}"] = source

if not cameras:
    for index in range(1, 5):
        key = f"CAMERA_SOURCE_{index:02d}"
        value = os.getenv(key, "").strip()

        if value:
            source = resolve_camera_source(value)
            cameras[f"camera_{index:02d}"] = source

person_model_path = str(model_path)
person_confidence = float(os.getenv("PERSON_CONFIDENCE", "0.35"))
phone_confidence = float(os.getenv("PHONE_CONFIDENCE", "0.50"))
head_pose_confidence = float(os.getenv("HEAD_POSE_CONFIDENCE", "0.35"))
head_pose_keypoint_confidence = float(os.getenv("HEAD_POSE_KEYPOINT_CONFIDENCE", "0.25"))
head_pose_keypoint_delta = float(os.getenv("HEAD_POSE_KEYPOINT_DELTA", "0.05"))
detection_image_size = int(os.getenv("DETECTION_IMAGE_SIZE",
        os.getenv("HEAD_POSE_IMAGE_SIZE",
            os.getenv("PERSON_IMAGE_SIZE", "960"),
        ),
    )
)
person_image_size = detection_image_size
phone_image_size = int(os.getenv("PHONE_IMAGE_SIZE", "512"))
head_pose_image_size = detection_image_size
# Live pipeline: "cascade" = person model finds/tracks people, then the pose model runs on each person
# crop; "pose" = the old single-stage mode (pose model alone).
detection_pipeline = os.getenv("DETECTION_PIPELINE", "cascade").strip().lower()
if detection_pipeline not in ("cascade", "pose"):
    detection_pipeline = "cascade"
pose_crop_confidence = float(os.getenv("POSE_CROP_CONFIDENCE", "0.25"))
pose_crop_image_size = int(os.getenv("POSE_CROP_IMAGE_SIZE", "320"))
pose_crop_padding = float(os.getenv("POSE_CROP_PADDING", "0.15"))
person_use_augment = (os.getenv("PERSON_USE_AUGMENT", "false").strip().lower()== "true")
person_detection_interval = 1
phone_detection_interval = int(os.getenv("PHONE_DETECTION_INTERVAL", "3"))
head_pose_hold_seconds = float(os.getenv("HEAD_POSE_HOLD_SECONDS", "1.5"))
head_down_violation_seconds = float(os.getenv("HEAD_DOWN_VIOLATION_SECONDS", "120"))
phone_class_id = int(os.getenv("PHONE_CLASS_ID", "67"))
person_tracker_config = os.getenv("PERSON_TRACKER_CONFIG","bytetrack.yaml")
_tracker_path = Path(person_tracker_config)

if (not _tracker_path.is_absolute() and (project_root / person_tracker_config).exists()):
    person_tracker_config = str(project_root / person_tracker_config)

multiple_person_limit_seconds = 120
multiple_person_cooldown_seconds = 1800
track_id_switch_max_seconds = 10.0
track_id_switch_center_ratio = 1.0
track_id_switch_iou_threshold = 0.10
absence_limit_seconds = 300
zone_margin_px = 60
track_grace_seconds = float(os.getenv("TRACK_GRACE_SECONDS", "1.5"))
inside_grace_seconds = float(os.getenv("INSIDE_GRACE_SECONDS", "2.5"))
display_width = 900
multiple_limit_seconds = 120
duplicate_iou_threshold = 0.65
duplicate_center_ratio = 0.25
model_path = str(model_path)
phone_model_path = str(phone_model_path)
person_model_path = str(person_model_path)
outputs_dir = Path(outputs_dir)

# Continuous learning (see docs/CONTINUOUS_LEARNING.md)
def env_bool(key, default):
    return os.getenv(key, str(default)).strip().lower() in ("1", "true", "yes", "on")

def env_int(key, default):
    try:
        return int(os.getenv(key, str(default)).strip())
    except ValueError:
        return default

def env_float(key, default):
    try:
        return float(os.getenv(key, str(default)).strip())
    except ValueError:
        return default

learning_dir = resolve_path("LEARNING_DATA_DIR", str(data_dir / "learning"))
# Model registry root: production/, candidates/, archive/ live here.
learning_models_dir = resolve_path("LEARNING_MODELS_DIR", str(models_dir))
# Collection
image_collection_enabled = env_bool("IMAGE_COLLECTION_ENABLED", True)
routine_sampling_enabled = env_bool("ROUTINE_SAMPLING_ENABLED", True)
uncertainty_collection_enabled = env_bool("UNCERTAINTY_COLLECTION_ENABLED", True)
routine_sample_interval = env_float("ROUTINE_SAMPLE_INTERVAL", 30)
uncertainty_min_interval = env_float("UNCERTAINTY_MIN_INTERVAL", 10)
max_images_per_camera_per_hour = env_int("MAX_IMAGES_PER_CAMERA_PER_HOUR", 120)
max_learning_storage_gb = env_float("MAX_LEARNING_STORAGE_GB", 20)
collection_queue_size = env_int("COLLECTION_QUEUE_SIZE", 16)
collection_jpeg_quality = env_int("COLLECTION_JPEG_QUALITY", 92)
# Uncertainty thresholds (a band just above each detection threshold)
uncertain_person_band = env_float("UNCERTAIN_PERSON_BAND", 0.15)
uncertain_phone_band = env_float("UNCERTAIN_PHONE_BAND", 0.15)
uncertain_keypoint_mean = env_float("UNCERTAIN_KEYPOINT_MEAN", 0.45)
occlusion_iou_threshold = env_float("OCCLUSION_IOU_THRESHOLD", 0.30)
lighting_change_threshold = env_float("LIGHTING_CHANGE_THRESHOLD", 25)
track_churn_threshold = env_int("TRACK_CHURN_THRESHOLD", 2)
# Quality / duplicate filtering
blur_threshold = env_float("BLUR_THRESHOLD", 60)
min_brightness = env_float("MIN_BRIGHTNESS", 20)
max_brightness = env_float("MAX_BRIGHTNESS", 240)
min_contrast = env_float("MIN_CONTRAST", 8)
duplicate_hash_distance = env_int("DUPLICATE_HASH_DISTANCE", 6)
duplicate_history_size = env_int("DUPLICATE_HISTORY_SIZE", 200)
# Annotation / review
image_review_required = True  # Not configurable: only approved images are trained on.
auto_annotation_enabled = env_bool("AUTO_ANNOTATION_ENABLED", True)
human_approval_required = True  # Not configurable, see docs.
# Retention (days, 0 = keep forever)
retention_pending_days = env_int("RETENTION_PENDING_DAYS", 30)
retention_rejected_days = env_int("RETENTION_REJECTED_DAYS", 7)
retention_approved_days = env_int("RETENTION_APPROVED_DAYS", 0)
# Datasets
split_session_hours = env_int("SPLIT_SESSION_HOURS", 4)
split_val_ratio = env_float("SPLIT_VAL_RATIO", 0.2)
split_test_ratio = env_float("SPLIT_TEST_RATIO", 0.1)
base_mix_ratio = env_float("LEARNING_BASE_MIX_RATIO", 1.0)
base_datasets = {
    task: os.getenv(f"LEARNING_BASE_DATASET_{task.upper()}", "").strip()
    for task in ("person", "phone", "pose")
}
# Training (hardware is detected at runtime; "auto" picks GPU when available)
continuous_training_enabled = env_bool("CONTINUOUS_TRAINING_ENABLED", True)
training_device = os.getenv("TRAINING_DEVICE", "auto").strip() or "auto"
training_half = env_bool("TRAINING_HALF", True)
training_image_size = env_int("TRAINING_IMAGE_SIZE", 640)
training_batch_size = os.getenv("TRAINING_BATCH_SIZE", "auto").strip() or "auto"
training_workers = os.getenv("TRAINING_WORKERS", "auto").strip() or "auto"
training_epochs = env_int("TRAINING_EPOCHS", 30)
training_patience = env_int("TRAINING_PATIENCE", 10)
training_gpu_memory_fraction = env_float("TRAINING_GPU_MEMORY_FRACTION", 0.6)
training_min_free_gpu_mb = env_int("TRAINING_MIN_FREE_GPU_MB", 1500)
# Validation acceptance thresholds
validation_min_map50_95_gain = env_float("VALIDATION_MIN_MAP_GAIN", 0.0)
validation_max_metric_drop = env_float("VALIDATION_MAX_METRIC_DROP", 0.02)
validation_max_camera_drop = env_float("VALIDATION_MAX_CAMERA_DROP", 0.05)
validation_max_latency_increase = env_float("VALIDATION_MAX_LATENCY_INCREASE", 0.5)
# Deployment: never automatic
auto_deploy_enabled = False  # AUTO_DEPLOY_ENABLED is deliberately ignored.
model_approval_required = True
model_rollback_enabled = env_bool("MODEL_ROLLBACK_ENABLED", True)

def mask_credentials(url):
    import re
    return re.sub(r"(://[^:/@\s]+:)[^@\s]*@", r"\1***@", str(url))

print("\nCAMERA CONFIGURATION")
for camera_id, source in cameras.items():
    print(camera_id, "=>", mask_credentials(source))
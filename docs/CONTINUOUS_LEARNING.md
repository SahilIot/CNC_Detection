# Continuous Learning System

The continuous-learning add-on lets the CNC monitoring application improve its
person, phone and pose models from your own camera footage:

```text
collect frames → review & correct annotations → build dataset → train
→ validate against the active model → administrator approves → deploy → (rollback)
```

> **Core rules**
> * Nothing collected from cameras is trained on until an administrator
>   **approves** that image's annotations.
> * No trained model replaces an active model until an administrator
>   **approves and deploys** it. There is no automatic deployment, and
>   `AUTO_DEPLOY_ENABLED` is deliberately ignored.
> * Training never overwrites an active model and runs in a separate
>   process, so live monitoring keeps running.

There is **no login**. The AI Model Management page is open like the rest of
the dashboard. A *Your name* field at the top of the page is required for
decisions (approve, reject, deploy, rollback, and so on) so the audit log
records who did what. Run the dashboard only on a trusted network.

---

## 1. Setup

Dependencies are unchanged: everything uses the existing `requirements.txt`
(Ultralytics, PyTorch, FastAPI, OpenCV).

Hardware is detected at runtime; nothing is tied to a particular machine:

| Situation | What happens |
|---|---|
| NVIDIA GPU + working driver + CUDA PyTorch | Training and inference use the GPU (device 0), mixed precision on, batch size chosen from free VRAM |
| No GPU, or CUDA not usable | Everything falls back to CPU automatically (training is much slower) |
| GPU runs out of memory while training | The job retries with half the batch size, down to 1, then fails with a clear message. Live monitoring is unaffected. |

To use a GPU, install the NVIDIA driver and the CUDA build of PyTorch that
matches it (see https://pytorch.org/get-started/locally/), for example:

```bash
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
```

Start the backend and dashboard as usual (see the main README). Continuous
learning starts with the backend; if it fails to start, the backend logs the
error and live monitoring continues without it.

Open the dashboard and click **AI Models** (top right), or go to
`http://<dashboard>/ai-models`.

## 2. Using it

### A. Collection overview
Counts of collected / today / awaiting review / approved / rejected images,
storage use, a per-camera table, and why uncertain frames were collected.
In the per-camera table you can **turn collection off for a camera** or
override its sampling interval and hourly limit.

### B. Annotation review
Filter by status, camera, date range, reason (routine / uncertain) and model.
Click an image to open the editor:

* AI suggestions are drawn **dashed**; your edits are solid.
* **Select** tool: drag a box to move it, drag corners to resize, drag
  keypoints. Double-click a keypoint to cycle *visible → occluded → not labelled*.
* **+ Person box / + Phone box** to add missing objects; **Del** removes the
  selected box; **Add keypoints** places a skeleton template on a person.
* **Re-run AI suggestions** re-annotates with the active models (keeps your edits).
* **Approve** (key `A`) saves and approves; **Reject** (`R`); `→`/`←` move
  between images. Approved and rejected images are locked; use **Reopen** to edit.

Approving means the annotations for **all three models** on that image are
complete and correct. An image with no boxes is a valid "nothing here"
example, which teaches the models to avoid false alarms.

Tick several thumbnails to approve or reject them in bulk (only after checking them).

### C. Datasets
**Build new version** creates an immutable, versioned YOLO dataset per model
from all approved images. The table shows train/val/test sizes, workplace vs
original images and recording sessions per split. **Export** downloads a
portable zip.

### D. Training
Choose the model and dataset version. Leave fields empty for the `.env`
defaults. *Start at* schedules the job for a quiet period. Shows live epoch
progress, metrics, GPU utilisation and memory, logs, and history. **Stop
safely** ends after the current epoch (no candidate is registered for a
stopped job). Interrupted jobs (crash, reboot, power loss) can be
**resumed** from their last checkpoint.

### E. Model comparison
For each trained model: precision, recall, mAP50, mAP50-95 (keypoint OKS
metrics for pose), false positives, false negatives, inference time and peak
GPU memory, compared with the active model **on the same fixed test split**,
plus per-camera, per-lighting and original-data breakdowns and every
acceptance check.

### F. Deployment
Active model per task with **Roll back**. Candidate list with **Approve /
Reject / Deploy**, plus the deployment history. Deploy asks whether to load
the model into running cameras immediately: each camera's new detector is
tested on that camera's latest frame first, and a camera keeps its current
model if that test fails.

### Audit log
Every administrative action (reviews, dataset builds, training jobs,
approvals, deployments, rollbacks, retention runs, camera settings) is recorded with
the name entered on the page.

## 3. Model states

| State | Meaning |
|---|---|
| Training | Job running (shown on the Training tab) |
| Validation | Candidate file created; comparison against the active model not finished yet |
| Candidate | Passed validation; waiting for an administrator |
| Approved | Approved by an administrator; can be deployed |
| Rejected | Failed validation (automatically) or rejected by an administrator; cannot be deployed |
| Active | Currently used by live monitoring |
| Archived | Previously active; kept for rollback |

Version 0 of each model is the model configured in `.env` (`MODEL_PATH`,
`PHONE_MODEL_PATH`, `HEAD_POSE_MODEL_PATH`). It is used in place and never
modified. Until a trained model is deployed, live monitoring keeps using the
`.env` paths unchanged (including TensorRT `.engine` files).

## 4. How it fits the existing application

| Existing piece | What changed |
|---|---|
| `cnc_backend/camera/worker.py` | Optional `collector` argument; after each processed frame it calls `collector.observe(...)`, which does only cheap checks and puts at most one frame copy on a bounded queue. If the queue is full the frame is dropped; the camera never waits. |
| `cnc_backend/monitoring/api.py` | Starts the learning services at startup, mounts `/learning/*`, loads phone and pose models through the deployment manager (falling back to `.env` paths), adds `reload_live_models` for deployments, and runs learning retention in the daily cleanup. |
| `cnc_backend/config.py` | New settings (section 6). Camera URLs printed at startup now hide passwords. |
| `cnc_frontend/web/app.py` | Mounts the AI Model Management routes (2 lines). |
| `cnc_frontend/templates/dashboard.html` | "AI Models" link in the header. |
| `cnc_frontend/database/cnc.sqlite3` | **Not used.** Learning data has its own SQLite database owned by the backend (under Docker the two services do not share a filesystem). |

The person detection model (`MODEL_PATH`) is **stage 1 of the live cascade**
(`DETECTION_PIPELINE=cascade`, the default): it detects and tracks people, then the
pose model runs on each person crop. It is trained, validated and versioned
independently of the pose model, and deploying a new person or pose version rebuilds
the cascade for running cameras (tracker IDs restart). With `DETECTION_PIPELINE=pose`
the person model is not used live.

### New backend package `cnc_backend/continuous_learning/`

| Module | Purpose |
|---|---|
| `db.py` | SQLite schema, ordered migrations (`schema_migrations` table), audit log |
| `hardware.py` | CUDA/CPU detection, VRAM-based batch size, GPU stats (`nvidia-smi` when present) |
| `image_filter.py` | Quality checks: sharpness (Laplacian variance), exposure, contrast; safe loading of corrupt files |
| `duplicate_detector.py` | Perceptual difference hash (dHash) with per-camera history |
| `collector.py` | Routine sampling + uncertainty triggers, rate/storage limits, background writer thread |
| `pre_annotator.py` | Live predictions → suggestions; on-demand re-annotation with the active models |
| `annotation_manager.py` | Review workflow (edit, approve, reject, reopen, bulk), per-camera settings |
| `dataset_manager.py` | Versioned YOLO datasets, session-based splits, original-data mixing, export |
| `trainer.py` | Job queue, scheduler, one job at a time, stop / cancel / resume, crash recovery |
| `train_job.py` | Training process entry point (fine-tune → register candidate → validate) |
| `validator.py` | Candidate vs active comparison and acceptance checks |
| `model_registry.py` | Versions, metadata, approvals, states |
| `deployment_manager.py` | Verified deployment, automatic restore on failure, rollback |
| `retention.py` | Retention policy |
| `services.py` | Wires the components together (API process and training processes) |
| `api.py` | `/learning/*` HTTP endpoints |

Frontend: `web/learning.py` (page + proxy), `templates/ai_models.html`, `static/ai_models.js`.

## 5. How the safeguards work

**Collection.** *Routine* samples: one frame per camera every
`ROUTINE_SAMPLE_INTERVAL` seconds. *Uncertain* samples (at most one per
`UNCERTAINTY_MIN_INTERVAL`) when: a person's confidence is just above the
threshold, a phone detection is uncertain, pose keypoints are unreliable, a
person is cut off by the frame edge, people overlap (occlusion), the tracker
loses or switches IDs, lighting changes suddenly, or a box has an unusual
shape. Low confidence is treated as "worth a look", not as an error. Frames
are then filtered for blur, exposure, contrast and near-duplicates, and
limited per camera per hour and by total storage. Live predictions are
stored as *suggestions* at no extra GPU cost.

> Live phone detection only runs on head-down people inside zones, so phone
> suggestions are incomplete by design. Use **Re-run AI suggestions** to run
> the phone model on the whole image.

**Datasets.** Only approved images are used. Labels keep the COCO class IDs
of the existing models (person = 0, cell phone = 67), so trained models stay
drop-in replacements and `PHONE_CLASS_ID` does not change. Pose datasets skip
images where a person has no keypoints (otherwise the model would learn to
ignore that person).

**No leakage.** Images are grouped into *sessions* (camera + date +
`SPLIT_SESSION_HOURS` block). Each whole session is assigned to train, val or
test by a stable hash, so near-identical frames never appear on both sides,
and the val/test sets stay fixed as data grows. A dataset build fails with a
clear message if train or val would be empty.

**Original data.** To reduce *catastrophic forgetting*, set
`LEARNING_BASE_DATASET_<TASK>` to a YOLO-format folder (`images/…` +
`labels/…`, for example a COCO subset). Each version mixes in up to
`LEARNING_BASE_MIX_RATIO` × (number of workplace images) of those examples,
keeping only the relevant class. The validator reports performance on them
separately ("original training data"), so forgetting shows up as a failed check.

**Training isolation.** Each job is a separate, lower-priority process
(`nice 10`) with a GPU memory cap (`TRAINING_GPU_MEMORY_FRACTION`). It only
starts when at least `TRAINING_MIN_FREE_GPU_MB` is free, one job at a time.
Training writes only to `data/learning/runs/` and `models/candidates/`.

**Validation.** Both models are evaluated on the same fixed test split (val
if test is empty). A candidate passes only if it meets **all** checks:
mAP50-95 gain ≥ `VALIDATION_MIN_MAP_GAIN`; precision, recall and mAP50 do not
drop by more than `VALIDATION_MAX_METRIC_DROP`; no camera, lighting or
original-data group drops by more than `VALIDATION_MAX_CAMERA_DROP`; latency
does not rise by more than `VALIDATION_MAX_LATENCY_INCREASE`. Failed
candidates are rejected automatically and **cannot be approved or deployed**.
Training loss is never used. False positives and negatives are derived from
the ground-truth count and the precision and recall Ultralytics reports at its
best-F1 threshold.

**Deployment.** Requires *approved* + *passed validation* (checked again at
deploy time) + an administrator name. Steps: verify the checksum → load the
candidate and run a test inference (task type, class 0 = person, phone class
present) → archive the active model → atomically replace
`models/production/<task>.pt` → load and test that copy again → update the
registry. If anything fails after the swap, the previous model is restored
and an `auto_restore` entry is logged.

**Privacy.** Collected images are served only through the API (no static
file mount) and never leave the machine. No face recognition or identity
data is stored: only boxes, keypoints and camera/time metadata. Retention
deletes old images automatically. Collection can be disabled per camera, and
all learning data is git-ignored.

## 6. Settings reference (`.env`, all optional)

| Setting | Default | Meaning |
|---|---|---|
| `IMAGE_COLLECTION_ENABLED` | `true` | Master switch for collection |
| `ROUTINE_SAMPLING_ENABLED` | `true` | Periodic representative samples |
| `UNCERTAINTY_COLLECTION_ENABLED` | `true` | Extra samples for uncertain situations |
| `ROUTINE_SAMPLE_INTERVAL` | `30` | Seconds between routine samples per camera |
| `UNCERTAINTY_MIN_INTERVAL` | `10` | Minimum seconds between uncertain samples per camera |
| `MAX_IMAGES_PER_CAMERA_PER_HOUR` | `120` | Hard per-camera rate limit |
| `MAX_LEARNING_STORAGE_GB` | `20` | Stop collecting above this size |
| `UNCERTAIN_PERSON_BAND` / `UNCERTAIN_PHONE_BAND` | `0.15` | "Uncertain" = confidence below threshold + band |
| `UNCERTAIN_KEYPOINT_MEAN` | `0.45` | Mean keypoint confidence below this = unreliable pose |
| `OCCLUSION_IOU_THRESHOLD` | `0.30` | Overlap between people that counts as occlusion |
| `LIGHTING_CHANGE_THRESHOLD` | `25` | Brightness jump (0–255) that counts as a lighting change |
| `TRACK_CHURN_THRESHOLD` | `2` | Recent appear/disappear events that count as tracking instability |
| `BLUR_THRESHOLD` / `MIN_BRIGHTNESS` / `MAX_BRIGHTNESS` / `MIN_CONTRAST` | `60` / `20` / `240` / `8` | Quality filter |
| `DUPLICATE_HASH_DISTANCE` / `DUPLICATE_HISTORY_SIZE` | `6` / `200` | Near-duplicate filter |
| `AUTO_ANNOTATION_ENABLED` | `true` | Store live predictions as suggestions |
| `RETENTION_PENDING_DAYS` / `RETENTION_REJECTED_DAYS` / `RETENTION_APPROVED_DAYS` | `30` / `7` / `0` | Delete images older than N days (0 = keep) |
| `SPLIT_SESSION_HOURS` | `4` | Session length for leakage-free splits |
| `SPLIT_VAL_RATIO` / `SPLIT_TEST_RATIO` | `0.2` / `0.1` | Share of sessions in val / test |
| `LEARNING_BASE_DATASET_PERSON` / `_PHONE` / `_POSE` | – | Folders with original examples |
| `LEARNING_BASE_MIX_RATIO` | `1.0` | Original examples per workplace image |
| `CONTINUOUS_TRAINING_ENABLED` | `true` | Allow training jobs |
| `TRAINING_DEVICE` | `auto` | `auto`, `cpu`, or a GPU index |
| `TRAINING_HALF` | `true` | Mixed precision (GPU only) |
| `TRAINING_IMAGE_SIZE` | `640` | Training image size |
| `TRAINING_BATCH_SIZE` | `auto` | Number, or `auto` (from free VRAM) |
| `TRAINING_WORKERS` | `auto` | Data-loader workers |
| `TRAINING_EPOCHS` / `TRAINING_PATIENCE` | `30` / `10` | Epochs / early-stopping patience |
| `TRAINING_GPU_MEMORY_FRACTION` | `0.6` | Max share of GPU memory a training job may use |
| `TRAINING_MIN_FREE_GPU_MB` | `1500` | Wait for this much free VRAM before starting |
| `VALIDATION_MIN_MAP_GAIN` | `0.0` | Required mAP50-95 improvement |
| `VALIDATION_MAX_METRIC_DROP` | `0.02` | Allowed drop in precision / recall / mAP50 |
| `VALIDATION_MAX_CAMERA_DROP` | `0.05` | Allowed drop on any camera / lighting / original-data group |
| `VALIDATION_MAX_LATENCY_INCREASE` | `0.5` | Allowed latency increase (0.5 = +50 %) |
| `MODEL_ROLLBACK_ENABLED` | `true` | Allow rollback |
| `LEARNING_DATA_DIR` | `cnc_backend/data/learning` | Images, DB, datasets, runs |
| `LEARNING_MODELS_DIR` | `cnc_backend/models` | Registry root (`production/`, `candidates/`, `archive/`) |

Not configurable on purpose: human approval of images, administrator
approval of models, and no automatic deployment.

## 7. Files on disk

```text
cnc_backend/data/learning/
  learning.sqlite3          learning database (WAL mode)
  images/<camera>/<date>/   collected frames
  datasets/<task>/vNNN/     immutable dataset versions (data.yaml, images/, labels/)
  runs/<task>/job_NNNN/     training runs: train.log, weights, validation_report.json
  exports/                  dataset zips
cnc_backend/models/
  production/<task>.pt      active trained model (only after a deployment)
  candidates/<task>_vNNN.pt trained candidates
  archive/<task>_vNNN.pt    previously active versions
```

## 8. Known limitations

* **GPU sharing.** Training on the same GPU as live inference slows inference.
  In a test, simulated live pose inference dropped from about 125 to about 65
  frames/s during training. It never stopped, and stayed well above camera
  frame rates, but with many cameras schedule training for quiet hours.
* **Running cameras** keep the model they started with unless you tick
  "load into running cameras" when deploying (or restart them). Hot reload
  restarts tracker IDs on that camera.
* **TensorRT.** After deploying a trained model, live cameras use its `.pt`
  file. Re-run `scripts/export_tensorrt.py` (pointing `.env` at the new
  production file) if you want a TensorRT engine for it.
* **Per-camera validation** needs at least 3 test images per camera or
  lighting group; smaller groups are not checked separately.
* **Phone suggestions** from live monitoring only cover head-down people in
  zones (see section 5).
* **The person model** is stage 1 of the live cascade; a hot reload restarts tracker IDs on running cameras.
* **No authentication** by design (requested). Anyone who can open the
  dashboard can approve and deploy. Keep the dashboard on a trusted network.
  State-changing requests require an `X-Requested-With` header so other
  websites cannot trigger them through a visitor's browser.

# CNC Detection and Monitoring Dashboard


## Project description

CNC Detection and Monitoring Dashboard is an on-premises application for
monitoring people and phone use in CNC work areas. Its goal is to help
operators and administrators see who is present in configured work zones and
receive a record when zone occupancy rules are exceeded. The system reads
camera or NVR RTSP streams, detects and tracks people, checks for phones in
work zones, and presents live video, zone counts, violation status, and event
history in a web dashboard.

Administrators can define work zones and set a separate allowed-person limit
for each zone, including zero. The application records events and supporting
screenshots so activity can be reviewed. It is intended for on-premises
monitoring and does not automatically discover cameras or adapt to camera IP
changes.

The application has two Python/FastAPI services:

1. **Detection backend** (`cnc_backend`) opens video sources, runs YOLO
   detection and tracking, applies safety rules, stores zone polygons and
   event files, and serves annotated MJPEG streams.
2. **Dashboard frontend** (`cnc_frontend`) stores machine settings in SQLite,
   provides the browser interface, and calls the backend over HTTP.

The backend and dashboard can run on the same Windows server. Keeping them on
the same host is the simplest setup; the dashboard can be exposed to a trusted
LAN while the backend remains bound to localhost.

> **Safety note:** This software uses computer-vision inference and is not a
> certified safety controller. Do not use it as a substitute for required
> machine guarding, emergency stops, or other certified safety systems.

## Contents

- [Project layout](#project-layout)
- [Requirements](#requirements)
- [Install on Windows](#install-on-windows)
- [Run with Docker](#run-with-docker)
- [Configure the backend](#configure-the-backend)
- [Connect cameras or an NVR](#connect-cameras-or-an-nvr)
- [Run locally](#run-locally)
- [Run on a LAN server](#run-on-a-lan-server)
- [Dashboard workflow](#dashboard-workflow)
- [Continuous learning (AI Model Management)](#continuous-learning-ai-model-management)
- [Zones and occupancy limits](#zones-and-occupancy-limits)
- [Detection and safety behavior](#detection-and-safety-behavior)
- [Events, screenshots, and persistent data](#events-screenshots-and-persistent-data)
- [HTTP API](#http-api)
- [Troubleshooting](#troubleshooting)
- [Operational and security notes](#operational-and-security-notes)

## Project layout

```text
CNC_Detection/
├── requirements.txt
├── README.md
├── cnc_backend/
│   ├── camera/                  # RTSP/file reader and per-camera worker
│   ├── detection/               # YOLO person tracking and phone detection
│   ├── display/                 # Annotated MJPEG frame rendering
│   ├── events/                  # CSV event log and screenshot management
│   ├── monitoring/
│   │   └── api.py               # Detection backend FastAPI application
│   ├── realtime/                # WebSocket hub + change-detecting status monitor
│   ├── safety/                  # Occupancy, absence, and violation rules
│   ├── tracking/                # Duplicate suppression and track matching
│   ├── tracking_configs/        # Tracker configuration
│   ├── zones/                   # Zone polygon storage and geometry
│   ├── data/
│   │   ├── outputs/             # Events, screenshots, and saved zone files
│   │   └── videos/              # Optional local test videos
│   ├── models/                  # YOLO weights (model files are not in Git)
│   └── config.py                # Backend settings and environment loading
└── cnc_frontend/
    ├── database/
    │   ├── db.py                # SQLite persistence helpers
    │   └── cnc.sqlite3          # Created/updated at runtime
    ├── monitoring/adapter.py    # HTTP client for the backend
    ├── realtime/                # Backend relay + browser WebSocket manager
    ├── static/                  # Dashboard CSS/JS (realtime.js = WebSocket client)
    ├── templates/               # Dashboard and machine pages
    └── web/app.py               # Dashboard FastAPI application
```

## Requirements

- Windows, macOS, or Linux. The commands below use Windows PowerShell.
- Python 3.10–3.12 is recommended. Python 3.14 is not recommended for the
  computer-vision dependency stack.
- Network access from the backend host to each camera/NVR RTSP stream.
- YOLO model weights compatible with Ultralytics. The repository's `.pt`
  model files are ignored by Git; provide the desired weights locally.
- NVIDIA GPU and a compatible CUDA/PyTorch setup are optional. The backend
  selects CPU when CUDA is unavailable.

Dependencies are listed in [`requirements.txt`](requirements.txt). If
installation or model loading fails, confirm the Python version and install
the PyTorch/Ultralytics build appropriate for the server hardware.

## Install on Windows

From the repository root:

```powershell
Set-Location C:\Users\Sahil\Downloads\CNC_Detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell does not allow virtual-environment activation, use its Python
executable directly:

```powershell
Set-Location C:\Users\Sahil\Downloads\CNC_Detection
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run with Docker

Docker Compose runs the dashboard and detection backend as separate
containers built from the same image. Install Docker Desktop (Windows or
macOS) or Docker Engine with the Compose plugin (Linux), then open a terminal
in the project root.

The YOLO weights are not included in the image or repository. Before starting
monitoring, place the weights in `cnc_backend\models\`:

```text
cnc_backend\models\yolo11l.pt
cnc_backend\models\yolo12n.pt
cnc_backend\models\yolo11n-pose.pt
```

These are the default person, phone, and pose model paths. The backend
container reads configuration from the project-root `.env` and
`cnc_backend\.env` files (the backend-specific file takes precedence), just
as it does when run locally. If using different filenames, set `MODEL_PATH`,
`PHONE_MODEL_PATH`, and `HEAD_POSE_MODEL_PATH` in one of those local files to
their paths inside the container, for example:

```dotenv
MODEL_PATH=/app/cnc_backend/models/person.pt
PHONE_MODEL_PATH=/app/cnc_backend/models/phone.pt
HEAD_POSE_MODEL_PATH=/app/cnc_backend/models/pose.pt
```

Keep model files and `.env` files private; they are excluded from the image
build context.

Build the image and start both services:

```powershell
docker compose up --build -d
```

Open <http://localhost:8000>. The dashboard reaches the backend using the
internal Compose address `http://backend:9001`; the backend API is published
only on `127.0.0.1:9001` on the host. Full Docker instructions (GPU, USB cameras,
persistent data, GitLab Container Registry): see [DOCKER_DEPLOYMENT.md](DOCKER_DEPLOYMENT.md). The dashboard is published on port
`8000` on all host interfaces, so restrict LAN access with the host firewall
when needed.

Useful commands:

```powershell
docker compose logs -f
docker compose stop
docker compose up -d
docker compose down
```

The `frontend-data` named volume preserves the dashboard's SQLite database,
including saved machine settings and camera credentials. The
`cnc_backend\data\outputs` bind mount preserves zones, event CSV files, and
screenshots in the project directory. Back up both before moving or removing
the deployment. `docker compose down -v` also removes the database volume and
should only be used when you intend to delete that saved data.

To deploy to another device, install Docker there and transfer the project
files, the required model weights, and any local `.env` configuration; then
run the same Compose command. Alternatively, publish the built
`cnc-detection:latest` image to a registry or transfer it with `docker save`
and `docker load`. The target still needs the Compose file, model weights,
and persistent data storage. Images must match the target's CPU architecture;
Docker alone does not provide GPU acceleration, and this deployment uses CPU
inference unless GPU support is separately configured. The container host
must also be able to reach the configured camera/NVR RTSP streams.

There may also be a separate `cnc_frontend\.venv` in a developer checkout.
Do not mix environments: each service must be run using a Python environment
that contains the project's dependencies. A single root `.venv` is the
simplest arrangement for both services.

Place the model weights on the server, for example:

```text
cnc_backend\models\yolo11n.pt
```

Set `MODEL_PATH` to the chosen person model. By default, phone detection uses
the separate YOLOv12 nano model at `cnc_backend\models\yolo12n.pt`; set
`PHONE_MODEL_PATH` to use different weights. The phone model must contain the
configured phone class (COCO class ID `67` by default).

Head-down posture detection uses an Ultralytics pose model. Place its weights at
`cnc_backend\models\yolo11n-pose.pt` or set `HEAD_POSE_MODEL_PATH` to another
compatible pose model. The default violation delay is five minutes with both a
phone detected and sustained head-down posture within a work zone. Pose
estimation uses visible COCO nose, eye, ear, shoulder, and hip keypoints, so
camera angle, lighting, and keypoint occlusion affect accuracy. The pose model
runs once per processed frame and provides the person
boxes, persistent tracker IDs, and keypoints together.

## Configure the backend

The backend loads the repository-root `.env` first, then
`cnc_backend\.env` if present; the backend-specific file overrides duplicate
values. Create a local `.env` rather than putting camera passwords in source
control. `.env` files and model weights are excluded by `.gitignore`.

Common environment variables read by `cnc_backend\config.py`:

| Variable | Purpose | Default |
|---|---|---|
| `MODEL_PATH` | Person-detection YOLO weights | `cnc_backend\models\yolo11n.pt` |
| `PHONE_MODEL_PATH` | Phone-detection YOLO weights | `cnc_backend\models\yolo12n.pt` |
| `HEAD_POSE_MODEL_PATH` | Head-pose YOLO pose weights | `cnc_backend\models\yolo11n-pose.pt` |
| `PERSON_CONFIDENCE` | Minimum person detection confidence | `0.40` |
| `PHONE_CONFIDENCE` | Minimum phone detection confidence | `0.50` |
| `HEAD_POSE_CONFIDENCE` | Minimum pose detection confidence | `0.35` |
| `HEAD_POSE_KEYPOINT_CONFIDENCE` | Minimum confidence for head and torso keypoints | `0.25` |
| `HEAD_POSE_KEYPOINT_DELTA` | Nose drop along the torso axis threshold, normalized by person height | `0.05` |
| `PHONE_DETECTION_INTERVAL` | Run phone detection every N frames | `3` |
| `HEAD_POSE_HOLD_SECONDS` | Keep the last certain pose result across uncertain keypoint frames | `1.5` |
| `HEAD_DOWN_VIOLATION_SECONDS` | Sustained phone-and-head-down delay before recording a violation | `300` |
| `PHONE_CLASS_ID` | Phone class ID in the phone model | `67` |
| `DETECTION_IMAGE_SIZE` | Full-frame YOLO pose/person detection and tracking image size | `960` |
| `PHONE_IMAGE_SIZE` | Phone model image size for person-crop detection | `512` |
| `PERSON_USE_AUGMENT` | Enable person model inference augmentation (`true`/`false`) | `false` |
| `PERSON_TRACKER_CONFIG` | Ultralytics tracker YAML or path | `bytetrack.yaml` |
| `TRACK_GRACE_SECONDS` | Track matching grace period | `1.5` |
| `INSIDE_GRACE_SECONDS` | Keep a briefly missed person counted | `2.5` |

Camera sources for the dashboard application are registered as machines in
the dashboard and stored in SQLite. Although `config.py` still reads the
legacy `CAMERA_01` ... `CAMERA_04` and `CAMERA_SOURCE_01` ...
`CAMERA_SOURCE_04` variables, those values do not register dashboard
machines or automatically start monitoring.

Example local configuration (replace placeholders with values supplied by
your camera/NVR administrator):

```dotenv
MODEL_PATH=models/yolo11n.pt
PHONE_MODEL_PATH=models/yolo12n.pt
HEAD_POSE_MODEL_PATH=models/yolo11n-pose.pt
CAMERA_01=rtsp://<user>:<password>@<nvr-address>:554/<vendor-channel-path>
PERSON_CONFIDENCE=0.40
PHONE_CONFIDENCE=0.50
PHONE_DETECTION_INTERVAL=3
HEAD_POSE_DETECTION_INTERVAL=3
PHONE_CLASS_ID=67
DETECTION_IMAGE_SIZE=960
PHONE_IMAGE_SIZE=512
```

`DETECTION_IMAGE_SIZE` controls the full-frame YOLO11 pose detector that
supplies both person boxes and pose keypoints. It defaults to 960 to retain
detail for smaller people without the cost of 1280 inference. Phone detection
uses separate YOLOv12 nano weights and runs on person crops at
`PHONE_IMAGE_SIZE` 512. The older `HEAD_POSE_IMAGE_SIZE` and
`PERSON_IMAGE_SIZE` variables are accepted as fallbacks when
`DETECTION_IMAGE_SIZE` is not set. The camera stream itself is still read at
native resolution; choose a camera/NVR main-stream URL if the source needs more
pixels.

The dashboard's machine settings are stored in its SQLite database and sent
to the backend when monitoring starts. The zone occupancy delay defaults to
120 seconds and the absence delay defaults to 300 seconds; both can be
adjusted per machine in the dashboard. These values are not controlled by
`CAMERA_XX` settings.

## Connect cameras or an NVR

The backend host—not the user's browser—must be able to open the RTSP source.
Confirm that:

1. The server can reach the camera or NVR on the network.
2. RTSP is enabled and the supplied account has permission to view the
   intended stream.
3. The complete RTSP URL works from the server (test it with VLC or another
   RTSP-capable player installed on the server).
4. The URL uses the correct vendor-specific channel path, port, and main or
   substream. NVR URL formats differ by manufacturer and model.

The dashboard's machine form currently accepts RTSP/RTSPS URLs. The backend
reader also supports local video files when a source path is supplied
directly to the backend API, which can be useful for development.

### Camera and NVR IP changes

The dashboard stores an RTSP URL for each machine. **The application does
not discover cameras, track a camera's changed IP, or update stored RTSP URLs
automatically.**

Recommended setup:

- Give the NVR a static address or DHCP reservation.
- When possible, connect the dashboard to an NVR channel URL rather than a
  camera's direct IP. This only remains stable if the NVR keeps the camera
  assigned to the same channel and exposes it through that URL.
- If using direct camera streams, set a static address or DHCP reservation
  for each camera.
- If an address or channel path changes, update that machine's RTSP URL in
  the application/database and restart monitoring.

The exact NVR RTSP path depends on its brand, model, channel numbering, and
stream selection. Obtain it from the NVR documentation or administrator; do
not assume one manufacturer's URL pattern will work on another.

The dashboard can request camera credentials after an RTSP authentication
failure. Credentials are stored in the frontend SQLite database keyed by
RTSP host and are reused for matching hosts. Protect that database like a
secret because the credentials are stored locally in it.

## Run locally

Open two PowerShell terminals from the repository. Start the backend first.

**Terminal 1 — backend:**

```powershell
Set-Location C:\Users\Sahil\Downloads\CNC_Detection\cnc_backend
..\.venv\Scripts\python.exe -m uvicorn monitoring.api:app --host 127.0.0.1 --port 9000
```

Alternatively, activate the root `.venv` and run:

```powershell
python -m uvicorn monitoring.api:app --host 127.0.0.1 --port 9000
```

Check backend health at <http://127.0.0.1:9000/health>.

**Terminal 2 — dashboard:**

```powershell
Set-Location C:\Users\Sahil\Downloads\CNC_Detection\cnc_frontend
..\.venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Or activate the root `.venv` first and use
`python -m uvicorn web.app:app --host 127.0.0.1 --port 8000`.

Open <http://127.0.0.1:8000>.

On Windows, the project-root `start_backend.bat` and `start_dashboard.bat`
launch the services separately. `start_cnc.bat` opens both services in
separate minimized command windows; leave them running while using the
dashboard. The dashboard listens on all server interfaces (port `8000`), so
for LAN use restrict access with Windows Firewall as described below.

The frontend uses `http://127.0.0.1:9000` as its backend by default. If the
backend runs on another machine, set `CNC_BACKEND_URL` in the frontend
terminal to that backend's reachable HTTP address before starting Uvicorn:

```powershell
$env:CNC_BACKEND_URL = "http://<backend-server-ip>:9000"
python -m uvicorn web.app:app --host 0.0.0.0 --port 8000
```

Use the correct ASGI import paths and working directories:

| Service | Working directory | Uvicorn application | Default port |
|---|---|---|---:|
| Backend | `cnc_backend` | `monitoring.api:app` | 9000 |
| Dashboard | `cnc_frontend` | `web.app:app` | 8000 |

Do not use `uvicorn api:app`; neither service has a top-level `api.py`.

## Run on a LAN server

For a single Windows server connected to the cameras/NVR and serving browser
clients on the local network:

1. Install Python dependencies and model weights on the server.
2. Configure and test the NVR/camera RTSP URL from that server.
3. Start the backend bound to localhost:

   ```powershell
   Set-Location C:\Users\Sahil\Downloads\CNC_Detection\cnc_backend
   ..\.venv\Scripts\python.exe -m uvicorn monitoring.api:app --host 127.0.0.1 --port 9000
   ```

4. Start the dashboard listening on the server's network interfaces:

   ```powershell
   Set-Location C:\Users\Sahil\Downloads\CNC_Detection\cnc_frontend
   ..\.venv\Scripts\python.exe -m uvicorn web.app:app --host 0.0.0.0 --port 8000
   ```

5. Allow inbound TCP port `8000` through Windows Firewall only from trusted
   LAN clients. Keep backend port `9000` private when both services run on
   the same server.
6. On a client computer, open `http://<server-LAN-IP>:8000`.

For a separate backend host, bind its backend service to an interface
reachable by the frontend server, restrict port `9000` to that frontend
server/network, and configure `CNC_BACKEND_URL` to the backend's address.
Do not expose either service directly to the public internet.

Uvicorn commands shown here run in the foreground and stop when the terminal
or process closes. For unattended operation, configure both commands to run
at server startup using an approved Windows service manager or Task Scheduler
under a dedicated account. Set the working directory, Python executable,
environment variables, log handling, and restart behavior explicitly. Ensure
the server has reliable power/network and that the configured account can
read model files and write to the database/output directories.

## Real-time updates (WebSocket)

The dashboard no longer polls REST endpoints for status. Status is pushed:

```text
camera workers / training process / model registry
        |  (sampled every 0.5-1 s, only CHANGES are published)
        v
cnc_backend  realtime.StatusMonitor -> RealtimeHub     ws://127.0.0.1:9000/ws
        |  one WebSocket, auto-reconnect
        v
cnc_frontend realtime.BackendRelay -> ClientManager    ws://<dashboard>:8000/ws
        |  (state cache = snapshot + events)
        v
browsers     static/realtime.js (reconnect, indicator, resync)
```

* **Snapshot first.** Every connection (and every reconnection) starts with a
  full `snapshot` message, then only changes follow.
* **Message format.** `{"type", "machine_id", "camera_id", "timestamp", "seq", "data"}`.
  Types: `snapshot`, `machine_status`, `camera_status`, `person_detection`,
  `phone_detection`, `monitoring_status`, `detection_event`, `training_status`,
  `training_hardware`, `model_status`, `model_deployment`, `collection_status`,
  `backend_status`, `heartbeat`, `pong`.
* **Inference is never blocked.** Workers only call a non-blocking queue
  operation when a safety event is logged. A slow or dead browser is dropped
  (it reconnects and gets a fresh snapshot); it cannot delay other clients.
* **No images or video** travel over the WebSocket; MJPEG streams and
  screenshots keep their existing HTTP endpoints.
* Reconnection uses exponential backoff (1 s up to 30 s). The page shows
  **Connected**, **Reconnecting** or **Disconnected** (also shown when the CNC
  backend itself is offline).
* REST stays for actions and history: start/stop, settings, zones, image review,
  training, approval/deployment, events, reports. The AI Models page still
  fetches its tables with REST *when a pushed event says something changed*.

No extra install is needed: `websockets` ships with `uvicorn[standard]`. If the
dashboard is behind a reverse proxy, enable WebSocket upgrades for `/ws`.

## Dashboard workflow

1. Open the dashboard and choose **Add Machine**.
2. Enter a machine name, RTSP URL, zone count, per-zone allowed-person
   limits, and timing settings.
3. Save the machine.
4. In the zone editor, draw each work area on the camera preview and click
   **Finish zone** for each polygon. Click **Save zones**; this saves the
   polygons without starting a stopped camera. Click **Start** when ready to
   begin monitoring.
5. Use the machine card's settings form to adjust each zone's allowed-person
   count or the per-machine event/absence delays. **Update settings** restarts
   a running monitor with the new configuration.
6. Use **Stop** to stop monitoring but retain the machine, settings, polygons,
   and history. Use **Delete** to remove the machine and its backend output
   data.
7. Use the preview link to open the per-machine monitor page. Recent events
   and saved screenshots are available from the dashboard.

Zone polygons are saved per generated camera ID (`camera_01`, `camera_02`,
etc.). Re-draw or update zones through the dashboard if the camera view or
work area changes.

## Continuous learning (AI Model Management)

The backend can collect useful frames from the cameras, let an administrator
review and correct the AI's annotations, train improved person/phone/pose
models in a separate process, and compare them against the active models.
New models are **never deployed automatically**: an administrator must
approve and deploy them from **AI Models** in the dashboard header, and every
deployment can be rolled back. See
[docs/CONTINUOUS_LEARNING.md](docs/CONTINUOUS_LEARNING.md) for setup,
settings and limitations.

## Zones and occupancy limits

Each zone has an independently configurable **maximum allowed number of
people from 0 to 50**. The machine-wide **Maximum people** value is a fallback
for zones without an explicit setting; it is not a lower bound on a zone's
limit.

- **Allowed = 0:** any person detected inside the zone is over the limit.
- **Allowed = 1 or more:** a violation timer starts when the deduplicated
  count is greater than that zone's limit.
- The dashboard's **Event delay (seconds)** is the over-limit delay. It
  defaults to 120 seconds (2 minutes).
- While over the limit, the dashboard status shows the violation start time
  after the delay has elapsed. When occupancy returns to the allowed count,
  the violation interval is closed and recorded.
- The timer is based on processed video time; displayed event timestamps use
  the backend computer's local clock.

For example, if a zone's limit is zero and a person enters at 09:00, the
two-minute timer starts. If the person remains in the zone, the violation
becomes active at about 09:02. If the person leaves at 09:05, the recorded
violation interval runs from the activation time (about 09:02) until the
violation clears (about 09:05).

## Detection and safety behavior

- Person detection uses an Ultralytics YOLO model and persistent tracking.
- The worker assigns a person to the closest zone using the bottom-center
  point of the person's bounding box (an estimate of foot position), not
  general box overlap. The configured 60-pixel boundary tolerance helps
  absorb small bounding-box shifts at zone edges.
- Duplicate detections are suppressed before zone counts are calculated.
- Track changes can be matched to existing physical-person locks to reduce
  double counting.
- A temporarily missing person remains counted during
  `INSIDE_GRACE_SECONDS` (2.5 seconds by default).
- **Over-limit timer:** starts when zone count exceeds the allowed count. It
  defaults to 120 seconds; the machine's **Event delay** setting controls it.
- **Absence timer:** starts when a tracked person leaves a zone, or when a
  previously present detection remains missing. It defaults to 300 seconds
  (5 minutes); the machine's **Absence delay** setting controls it. This is
  separate from the over-limit timer. It does not replace or delay a
  zero-person-zone violation.
- A `PERSON_ABSENCE_INTERVAL` event is recorded if the person is matched back
  to the zone after the configured absence period. The five-minute setting
  does not itself activate the over-limit violation.
- Phone detection runs on person crops at the configured processed-frame
  interval. Its latest positive result is reused only until the next scheduled
  check; phone-only detections do not create violation events.
- Head-down posture is estimated from nose, eyes, ears, shoulders, and hips in
  the tracked pose. A violation is recorded only while a person inside a work
  zone is simultaneously head-down and has a detected phone continuously for
  `HEAD_DOWN_VIOLATION_SECONDS` (300 seconds by default). One
  `HEAD_DOWN_PHONE_VIOLATION` event is added to that camera's `events.csv` and
  an annotated screenshot is saved. The live camera view
  displays the tracked pose skeleton and head-down timer on the same processed
  frame as the detection; violation screenshots also include the pose skeleton.
  The timer resets when either condition is no longer detected or the person
  leaves the zone.
- Violation and absence event screenshots are saved with the event data. A
  violation interval is recorded when the over-limit condition
  clears; the dashboard can show the active violation's start time while it
  is ongoing.
- The computer's local wall clock is used for event timestamps. The CCTV
  timestamp overlay is not read by OCR.

## Events, screenshots, and persistent data

Persistent data is stored in different places:

| Data | Location |
|---|---|
| Machine names, RTSP URLs, occupancy settings, and camera credentials | `cnc_frontend\database\cnc.sqlite3` |
| Saved normalized zone polygons | `cnc_backend\data\outputs\camera_zones\` |
| Event CSV files and screenshots | `cnc_backend\data\outputs\cameras\<camera_id>\` |
| Model weights | `cnc_backend\models\` or the configured `MODEL_PATH`, `PHONE_MODEL_PATH`, and `HEAD_POSE_MODEL_PATH` |

Each camera's event history is stored in an `events.csv` file and screenshots
in its `screenshots` directory. Events include a wall-clock timestamp,
video-relative time, event type, track IDs, and details. The dashboard supports
opening screenshots and deleting individual or selected events.
The detection backend automatically deletes screenshot files more than 15 days
old at startup and once per day while running. Event CSV history is retained;
events whose screenshots have expired remain available without an image.

The frontend SQLite database and backend output directory are runtime data;
back them up before replacing or reinstalling the project. The Git ignore
rules exclude database files, local `.env` files, model weights, videos, logs,
and generated outputs.

Machine configuration and zone polygons persist across service restarts.
Active camera workers are in memory and are not automatically restarted by
the application after a server reboot. Start monitoring again from the
dashboard unless you have separately configured a reliable service startup
workflow.

## HTTP API

### Dashboard frontend

The dashboard serves HTML pages and proxies selected backend resources:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Dashboard |
| `GET` | `/machines/{machine_id}/monitor` | Machine preview/settings page |
| `POST` | `/machines` | Add a machine |
| `POST` | `/machines/{machine_id}/start-monitoring` | Start monitoring and save submitted zones |
| `GET` | `/machines/{machine_id}/preview` | Fetch a one-frame camera preview |
| `GET` | `/machines/{machine_id}/zones` | Check whether saved zones exist |
| `POST` | `/machines/{machine_id}/zones` | Save polygons; apply them immediately if monitoring is running |
| `POST` | `/machines/{machine_id}/settings` | Update machine settings |
| `POST` | `/machines/{machine_id}/stop` | Stop monitoring |
| `POST` | `/machines/{machine_id}/delete` | Delete machine and backend outputs |
| `WS` | `/ws` | Real-time status stream for the dashboard (see [Real-time updates](#real-time-updates-websocket)) |
| `POST` | `/api/camera-credentials` | Save credentials for an RTSP host |
| `GET` | `/backend/detection/{camera_id}/stream` | Proxied MJPEG stream |
| `GET` | `/backend/outputs/{file_path}` | Proxied screenshot/output |
| `GET` | `/api/events` | Recent events |
| `GET` | `/api/events/export.xlsx` | Download events as an Excel workbook; accepts optional `machine_id` to export one machine |
| `POST` | `/api/events/delete` | Delete selected events |
| `POST` | `/api/events/{event_id}/delete` | Delete an event |

### Detection backend

The backend listens on port `9000` by default:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Health check |
| `WS` | `/ws` | Real-time status/event stream (snapshot + changes), consumed by the dashboard |
| `POST` | `/detection/preview` | Fetch a camera preview frame |
| `POST` | `/detection/start` | Start a worker and optionally save zones |
| `POST` | `/detection/{camera_id}/stop` | Stop a worker |
| `DELETE` | `/detection/{camera_id}` | Stop a worker and delete that camera's output directory |
| `GET` | `/detection/{camera_id}/status` | Running state and zone occupancy |
| `GET` | `/detection/{camera_id}/zones` | Saved zone status |
| `POST` | `/detection/{camera_id}/zones` | Validate and save normalized zone polygons |
| `GET` | `/detection/{camera_id}/stream` | Annotated MJPEG stream |
| `GET` | `/events` | List event records |
| `POST` | `/events/delete` | Delete selected event IDs |
| `DELETE` | `/events/{event_id}` | Delete one event |
| `GET` | `/outputs/...` | Serve generated screenshots |

The interactive API documentation is available at `/docs` on each FastAPI
service while it is running.

## Troubleshooting

### Live video is seconds or minutes behind / dashboard shows "Reconnecting…"

Press **Shift+D** on any dashboard page (or open it with `?diag=1`) to show the live diagnostics panel:
frame age, how far the camera stream trails real time, inference/encode time, skipped frames, viewers,
WebSocket reconnects, round-trip time and the backend event-loop lag. How to read it:

- **Stream lag grows or "Resyncs" climbs** – the backend cannot decode/process the camera stream as fast as the
  camera produces it. Over RTSP/TCP nothing is ever dropped for you, so the delay accumulates. The reader now
  re-opens a stream that trails the camera by more than `CAMERA_MAX_LAG_SECONDS` (default 3, `0` disables),
  but the real fix is less load: a lower-resolution sub-stream, fewer simultaneous cameras, or a GPU
  (`INFERENCE_CONCURRENCY=1`–`2` stops many cameras from oversubscribing one GPU/CPU).
- **Frame age is small but detections are late** – inference is slower than capture. The picture is always the
  newest frame; boxes follow at the speed of the detector (`detections_age_ms`).
- **Backend loop lag above ~200 ms** – something is starving the backend's event loop (CPU saturation);
  WebSocket heartbeats are delayed by the same amount. A warning is logged when it exceeds 1 s.
- Other settings: `LIVE_JPEG_QUALITY` (default 80), `LIVE_STREAM_MAX_FPS` (default 25) and `CAMERA_FFMPEG_OPTIONS`
  (FFmpeg capture options; default is TCP plus low-latency flags). Collection images keep their own
  `COLLECTION_JPEG_QUALITY` and are never taken from the live view.

### `"WebSocket /ws" 403` / `connection rejected (403 Forbidden)` in the terminal

- **Restart both services.** If the dashboard or backend was started before the WebSocket update, the old
  process has no `/ws` route and answers 403 while the browser already loads the new JavaScript. Stop every
  `python`/`uvicorn` process on ports 8000 and 9000 (`Get-NetTCPConnection -LocalPort 8000,9000`), then start again.
  A healthy start prints `Realtime: WebSocket endpoint registered at /ws` (both processes) and
  `Realtime: connected to backend stream ...` (dashboard).
- **Opened through a proxy or alias?** The dashboard refuses pages whose `Origin` differs from the `Host` header
  (localhost / 127.0.0.1 / ::1 on the same port are treated as the same). It logs
  `Realtime: refused WebSocket ... Origin ... does not match Host ...`. Set
  `CNC_WS_ALLOWED_ORIGINS=https://cnc.example.com,other-host:8000` to trust additional origins.

### `Could not import module` when starting Uvicorn

Use the service's working directory and import path shown in
[Run locally](#run-locally). The backend is `monitoring.api:app` from
`cnc_backend`; the frontend is `web.app:app` from `cnc_frontend`.

### Dashboard returns `502 Bad Gateway`

Confirm the backend is running and responds at
<http://127.0.0.1:9000/health>. If it runs on another server, verify
`CNC_BACKEND_URL`, firewall rules, and network reachability from the frontend
host.

### Camera preview or live stream is blank

- Check RTSP URL syntax, credentials, channel path, and camera/NVR permissions.
- Test the stream from the backend host with an RTSP-capable player.
- Confirm the backend host can reach the NVR/camera and the RTSP port is
  allowed through network firewalls.
- Check the backend console for camera-open, frame-read, or worker errors.
- The browser does not open RTSP directly; it displays the backend's MJPEG
  stream.

### Monitoring will not start

- Draw and save the configured number of zones using the dashboard zone
  editor.
- Check that saved zone count matches the configured zone count.
- Confirm model weights exist at `MODEL_PATH` and
  `HEAD_POSE_MODEL_PATH` and are compatible with Ultralytics.
- Check the backend logs for camera, model, or phone-class configuration
  errors.

### `python-multipart` or other dependency errors

Install requirements into the same Python environment used to run the failing
service:

```powershell
Set-Location C:\Users\Sahil\Downloads\CNC_Detection
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Dashboard says Running but the worker stopped

Check backend output for per-camera processing errors and verify the current
camera/NVR RTSP URL. A worker runs in process memory; after a server or
backend restart, start the camera again from the dashboard.

### Counts or violation status do not match expectations

Check the machine's assigned zone polygons, person detection/tracking
quality, and configured per-zone allowed count. Only a person's bottom-center
point assigns them to a zone. The active over-limit timer is separate from
the five-minute absence timer.

### Uvicorn does not stop immediately

Stop active monitoring and close browser pages holding live MJPEG streams,
then stop the dashboard and backend processes. For controlled shutdowns,
Uvicorn supports `--timeout-graceful-shutdown`.

## Operational and security notes

- The dashboard and backend do **not** provide user login or role-based
  access control. Run them only on a trusted, restricted network.
- Do not expose ports `8000` or `9000` directly to the public internet.
- Treat the SQLite database as sensitive because it can contain RTSP
  credentials. Restrict filesystem permissions and include it in secure
  backups.
- Do not commit `.env` files, RTSP URLs containing credentials, database
  files, generated event data, or model weights.
- Keep the server clock synchronized; event timestamps are taken from the
  backend machine's local clock.
- Monitor disk space for event CSVs and screenshots, and establish a retention
  and backup policy appropriate for the site.
- The backend serves annotated frames and event images to the frontend; size
  CPU/GPU resources and network capacity for the number and resolution of
  simultaneous camera streams.

## Contributing and repository policies

- [Contributing guidelines](CONTRIBUTING.md)
- [Code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md)
- [License](LICENSE)

Bug reports and feature requests can be submitted using the GitHub issue
forms. Pull requests should follow the checklist in the pull request template.

The suggested GitHub repository description is:

> On-premises CNC safety monitoring with YOLO person and phone detection, RTSP/NVR streams, configurable work zones, and a live dashboard.

Set this text in the repository's **About** section on GitHub; it is repository
metadata and is not controlled by files in this checkout.

# Docker deployment

Two services from one image: **backend** (cameras, AI, events, continuous learning) and **dashboard** (web UI).
The dashboard talks to the backend at `http://backend:9001` (the compose service name). Video is streamed by the
backend and proxied by the dashboard; the dashboard `/ws` WebSocket relays the backend `/ws`. Nothing about the
application's routes, WebSocket behaviour or Origin check is changed by Docker.

| Service | Container port | Published on host | Notes |
|---|---|---|---|
| dashboard | 8000 | `0.0.0.0:8000` (`CNC_DASHBOARD_HOST_PORT`, `CNC_DASHBOARD_BIND`) | open <http://localhost:8000> |
| backend | 9001 (`CNC_BACKEND_PORT`) | `127.0.0.1:9001` only (`CNC_BACKEND_HOST_PORT`) | host access is for health checks / scripts |

Port 9000 is not used (Graylog commonly owns it). Running the app without Docker still defaults to 9000.

## Requirements
- Linux x86-64 (also works on Windows/macOS with Docker Desktop, but USB cameras and GPU pass-through are Linux-only here).
- Docker Engine 24+ with the Compose plugin v2 (`docker compose version`). Install: <https://docs.docker.com/engine/install/>.
- 8 GB RAM minimum, 16 GB recommended for several cameras; ~6 GB disk for the CPU image (more for a CUDA image) plus your data.
- YOLO weights (`.pt`) are **not** in the image: put them in `cnc_backend/models/` (or `CNC_MODELS_DIR`). The folder must be
  writable by uid 1000 (`sudo chown -R 1000:1000 cnc_backend/models`) because the model registry writes candidates/archive there.

## Build and run
```bash
cp .env.example .env            # optional; defaults work
docker compose build
docker compose up -d
docker compose ps
docker compose logs -f
docker compose down             # stops; data volumes are kept
```
`docker compose down -v` **deletes the data volumes**. Do not use `-v` unless you want that.

## Cameras
- **RTSP / network cameras:** nothing to configure. Enter the RTSP URL in the dashboard. The containers must be able to reach the
  camera's network (the default bridge network can reach your LAN). Do not put camera passwords in `.env` or the image.
- **USB cameras (Linux):** `docker compose -f docker-compose.yml -f docker-compose.usb-camera.yml up -d` maps `/dev/video0`
  (edit the device in that file) and adds the host `video` group (`VIDEO_GID`, from `getent group video | cut -d: -f3`).
  No privileged mode. Whether a given USB camera works through the container has to be verified on your hardware.

## GPU (optional)
CPU is the default and always works. For NVIDIA:
1. Install the NVIDIA driver and the NVIDIA Container Toolkit on the host.
2. Build with a CUDA torch: `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 docker compose build`
3. Start: `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d`
4. Verify: `docker compose exec backend python -c "import torch;print(torch.cuda.is_available())"` must print `True`.

GPU acceleration has **not** been tested by the author of this configuration; confirm step 4 and measure on your hardware.

## Environment variables
All are optional and documented in `.env.example` (deployment, model paths, detection thresholds, live-view and
continuous-learning settings). `CNC_BACKEND_URL` for the dashboard is set by compose to `http://backend:<port>`.
Behind a reverse proxy or alias hostname, add the page's origin to `CNC_WS_ALLOWED_ORIGINS`; the WebSocket Origin check stays enabled.

## Persistent data
| What | Where in the container | Stored in |
|---|---|---|
| Events, screenshots, zones (`outputs/`), learning DB (`learning/learning.sqlite3`) and collected images, videos | `/app/cnc_backend/data` | volume `backend-data` |
| Model weights, candidates, production, archive | `/app/cnc_backend/models` | host folder `CNC_MODELS_DIR` (default `./cnc_backend/models`) |
| Dashboard database (machines, settings) | `/data/cnc.sqlite3` | volume `dashboard-data` |
| Logs | stdout | `docker compose logs` (json-file driver, 5 x 20 MB rotation) |

Volume names are prefixed with the compose project (`cnc-detection_backend-data`). Back up: `docker run --rm -v cnc-detection_backend-data:/d -v "$PWD":/b alpine tar czf /b/backend-data.tgz -C /d .`
To use a host folder instead of a named volume, replace `backend-data:` in the `volumes:` of `docker-compose.yml` with a path (it must be writable by uid 1000).

## Troubleshooting
- `docker compose ps` shows backend `unhealthy`: `docker compose logs backend`. Missing weights are the usual cause: check `cnc_backend/models`.
- Permission denied writing models/data: `sudo chown -R 1000:1000 cnc_backend/models`.
- Dashboard shows Reconnecting: confirm the backend is healthy; the dashboard log lines `Realtime[dashboard->backend]` name the failing link.
- `/ws` returns 403 from the browser: the page origin differs from the Host; add it to `CNC_WS_ALLOWED_ORIGINS`.
- Port in use: set `CNC_DASHBOARD_HOST_PORT` / `CNC_BACKEND_HOST_PORT`.
- No camera video in the container: test the RTSP URL from the container: `docker compose exec backend python -c "import cv2,sys;c=cv2.VideoCapture(sys.argv[1]);print(c.isOpened())" 'rtsp://...'`.

## GitLab Container Registry
Project: `https://gitlab.com/new-era-machine-group/CNC_Detection` (from your git remote `gitlab`).
Registry image: `registry.gitlab.com/new-era-machine-group/cnc_detection` (registry paths are lowercase).
Container Registry must be enabled for the project and you need at least Developer role to push. Neither has been checked.

```bash
# login: use a personal/project access token with read_registry + write_registry (or a deploy token); never your password
echo "$GITLAB_TOKEN" | docker login registry.gitlab.com -u <your-gitlab-username> --password-stdin

docker compose build
docker tag registry.gitlab.com/new-era-machine-group/cnc_detection:latest registry.gitlab.com/new-era-machine-group/cnc_detection:$(git rev-parse --short HEAD)
docker push registry.gitlab.com/new-era-machine-group/cnc_detection:latest
docker push registry.gitlab.com/new-era-machine-group/cnc_detection:$(git rev-parse --short HEAD)
```
`.gitlab-ci.yml` does this automatically on pushes to `main` (kaniko, using GitLab's built-in `CI_REGISTRY_*` variables, no secrets
in the file). A manual `build-gpu` job builds the CUDA variant (`-cu121` tags).

### On another computer
```bash
git clone https://gitlab.com/new-era-machine-group/CNC_Detection.git && cd CNC_Detection
docker login registry.gitlab.com            # access token with read_registry
cp .env.example .env
mkdir -p cnc_backend/models && sudo chown -R 1000:1000 cnc_backend/models   # then copy your .pt weights in
docker compose pull && docker compose up -d
```

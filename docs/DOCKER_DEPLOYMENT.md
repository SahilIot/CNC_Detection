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

## Quick start (CPU, no extra files)
```bash
cp .env.example .env                                  # optional
mkdir -p cnc_backend/models && sudo chown -R 1000:1000 cnc_backend/models   # then copy your .pt weights in
docker compose build && docker compose up -d
docker compose ps                                     # wait for "healthy", then open http://localhost:8000
docker compose down                                   # stop; your data is kept
```
`.env` stays on your computer: it is git-ignored and excluded from the image, so no camera passwords or tokens are baked in.
Everything is read from it at start-up. Variables the application does not use are ignored.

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

## Build locally
```bash
docker compose build                     # CPU image, tagged cnc-detection:latest
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 docker compose build   # CUDA image (see GPU section)
docker compose up -d                     # run it (see "Build and run" above)
```

## GitHub Container Registry (GHCR)
The workflow `.github/workflows/docker-build.yml` builds the image on every push to `main` and publishes it to
`ghcr.io/<owner>/<repository>` (your GitHub owner and repository name, lowercase; the workflow derives them itself).
It logs in with the built-in `GITHUB_TOKEN` and needs only `contents: read` and `packages: write`; there are no secrets to add.

| Image tag | Built by | Contents |
|---|---|---|
| `<short commit SHA>`, `latest` | every push to `main`, or Actions > Docker build > Run workflow > `cpu` | CPU torch |
| `<short commit SHA>-cu121`, `latest-cu121` | Actions > Docker build > Run workflow > `cuda` (manual only) | CUDA 12.1 torch |

Repository **Settings > Actions > General > Workflow permissions** must allow workflows to run; the workflow requests its own
package-write permission. The first run creates the package; the image is labelled with the repository so GitHub links the package to it.

### Authenticate with GHCR
Needed to pull a **private** package, or to push by hand. Create a personal access token (classic) with `read:packages`
(pull) or `write:packages` (push) at GitHub > Settings > Developer settings > Personal access tokens. Never commit it.
```bash
echo "$GHCR_TOKEN" | docker login ghcr.io -u <your-github-username> --password-stdin
```

### Pull and run on another computer
```bash
git clone https://github.com/<owner>/<repository>.git && cd <repository>
cp .env.example .env
# in .env set:  CNC_IMAGE=ghcr.io/<owner>/<repository>   (lowercase)   and optionally CNC_TAG=<short SHA> to pin a version
mkdir -p cnc_backend/models && sudo chown -R 1000:1000 cnc_backend/models   # then copy your .pt weights in
docker login ghcr.io -u <your-github-username>     # not needed once the package is public
docker compose pull
docker compose up -d
```
For the CUDA image use `CNC_TAG=latest-cu121` and the GPU override file (see GPU section).

### Make the package public (team can pull without logging in)
A package linked to a repository inherits that repository's access permissions, but not its visibility, so a package from a private
repository starts private. To publish it: GitHub > your profile (or organization) > **Packages** > open the package >
**Package settings** > Danger Zone > **Change visibility** > Public, then type the package name to confirm. Public container images
can be pulled anonymously. GitHub's documentation states that a package cannot be made private again once it is public, so be sure
the image contains nothing you want to keep private (this project's image contains the code but no model weights, data or secrets).
Organizations can restrict who may change package visibility.

### Push by hand (optional)
```bash
docker tag cnc-detection:latest ghcr.io/<owner>/<repository>:latest
docker push ghcr.io/<owner>/<repository>:latest
```

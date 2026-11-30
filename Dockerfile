# CNC Detection - one image, two services (backend + dashboard); docker-compose.yml picks the command.
# One image for GPU and CPU: PyTorch is the CUDA 12.8 build (needed by NVIDIA Blackwell GPUs, works on older NVIDIA GPUs too).
# With no GPU available the same image simply runs on the CPU. start.sh / start.bat choose the mode at start time.
#   Build:  docker build -t cnc-detection:1.0.0 .
# (single stage on purpose: nothing is compiled, so a multi-stage build would save nothing)
FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgl1 / libglib2.0-0: required by the non-headless OpenCV wheel that ultralytics installs.
# (OpenCV's wheel bundles FFmpeg, so RTSP needs no extra system package.)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid "${APP_GID}" app \
    && useradd --uid "${APP_UID}" --gid app --create-home --shell /usr/sbin/nologin app

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url "${TORCH_INDEX_URL}" torch==2.11.0 torchvision==0.26.0 \
    && python -m pip install -r requirements.txt \
    && python -c "import torch, lap; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| lap', lap.__version__)"

# Starting ("baseline") models, baked into the image so no external models folder is needed. Read-only and owned by root:
# the app user can read them but training/deployment can never overwrite them. The model registry references them in
# place as version 0; trained models live in the data volume (LEARNING_MODELS_DIR), never here.
COPY baseline_models /opt/cnc/baseline_models
RUN cd /opt/cnc/baseline_models && sha256sum -c SHA256SUMS \
    && rm -f README.txt \
    && chown -R root:root /opt/cnc && chmod 0555 /opt/cnc /opt/cnc/baseline_models && chmod 0444 /opt/cnc/baseline_models/*

COPY cnc_backend ./cnc_backend
COPY cnc_frontend ./cnc_frontend

# COPY keeps the host file modes; a file saved with owner-only permissions (0600) would be unreadable by the non-root app user.
# Make the source world-readable (and not group/world-writable) regardless of how it was saved on the build machine.
RUN chmod -R a+rX,go-w /app/cnc_backend /app/cnc_frontend

# Writable locations. Named volumes mounted here inherit this ownership, so the non-root user can write.
RUN mkdir -p /app/cnc_backend/data /app/cnc_backend/models /data /home/app/.config/Ultralytics \
    && chown -R app:app /app/cnc_backend/data /app/cnc_backend/models /data /home/app

USER app
# Ultralytics writes its settings file here; keep it out of the read-only parts of the image.
ENV YOLO_CONFIG_DIR=/home/app/.config/Ultralytics
# Defaults point at the bundled baseline models (a .env / compose environment still overrides them).
ENV MODEL_PATH=/opt/cnc/baseline_models/yolo11s.pt \
    PHONE_MODEL_PATH=/opt/cnc/baseline_models/yolo12n.pt \
    HEAD_POSE_MODEL_PATH=/opt/cnc/baseline_models/yolo11n-pose.pt
EXPOSE 9001 8000

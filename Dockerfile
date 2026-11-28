# CNC Detection - one image, two services (backend + dashboard); docker-compose.yml picks the command.
# CPU by default. GPU build:  docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
# (single stage on purpose: nothing is compiled, so a multi-stage build would save nothing)
FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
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
    && python -m pip install --index-url "${TORCH_INDEX_URL}" torch torchvision \
    && python -m pip install -r requirements.txt

COPY cnc_backend ./cnc_backend
COPY cnc_frontend ./cnc_frontend

# Writable locations. Named volumes mounted here inherit this ownership, so the non-root user can write.
RUN mkdir -p /app/cnc_backend/data /app/cnc_backend/models /data /home/app/.config/Ultralytics \
    && chown -R app:app /app/cnc_backend/data /app/cnc_backend/models /data /home/app

USER app
# Ultralytics writes its settings file here; keep it out of the read-only parts of the image.
ENV YOLO_CONFIG_DIR=/home/app/.config/Ultralytics
EXPOSE 9001 8000

Baseline (starting) models bundled into the Docker image at /opt/cnc/baseline_models (read-only there).
These are byte-for-byte copies of the verified files in cnc_backend/models/ (see SHA256SUMS).
yolo11s.pt = person, yolo12n.pt = phone, yolo11n-pose.pt = head/person pose.
Trained models are NOT stored here: they live in the persistent Docker volume (see the deployment guide).

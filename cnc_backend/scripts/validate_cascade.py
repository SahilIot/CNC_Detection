#!/usr/bin/env python3

import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from detection.cascade_detector import CascadeDetector  # noqa: E402
from detection.pose_detector import PoseDetector  # noqa: E402


def load_images(paths):
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")) if p.is_dir() else [p]
    return [(f.name, cv2.imread(str(f))) for f in files if cv2.imread(str(f)) is not None]


def gpu_mb():
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None


def make_cascade(a, share=True):
    return CascadeDetector(a.person, a.pose, a.device, a.half, a.person_conf, a.imgsz,
                           a.crop_conf, a.crop_size, 0.25, 0.05, a.crop_padding, share_pose_model=share)


def make_single(a):
    return PoseDetector(a.pose, a.device, a.half, a.single_conf, a.imgsz, 0.25, 0.05)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * q))] if values else None


def check_image(a, name, frame, truth):
    h, w = frame.shape[:2]
    cascade, single = make_cascade(a), make_single(a)
    cascade.warmup(frame)
    t = time.perf_counter()
    dets = cascade.detect(frame, a.tracker, False)
    cascade_ms = (time.perf_counter() - t) * 1000
    timing = dict(cascade.last_timing)
    old = single.detect(frame, a.tracker, False)

    row = {"image": name, "size": [w, h], "cascade_people": len(dets), "single_stage_people": len(old),
           "with_pose": sum(d["keypoints"] is not None for d in dets), "cascade_ms": round(cascade_ms, 1),
           "person_ms": round(timing["person_ms"], 1), "pose_ms": round(timing["pose_ms"], 1),
           "crops": timing["crops"]}
    if truth is not None:
        row["truth"] = truth
        row["count_error"] = len(dets) - truth

    # keypoints must fall on their own person (full-frame coordinates)
    inside, total = 0, 0
    for d in dets:
        if d["keypoints"] is None:
            continue
        x1, y1, x2, y2 = d["box"]
        padx, pady = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        for (x, y), c in zip(d["keypoints"], d["keypoint_conf"]):
            if c >= 0.5:
                total += 1
                inside += int(x1 - padx <= x <= x2 + padx and y1 - pady <= y <= y2 + pady)
    row["confident_keypoints_inside_own_box"] = f"{inside}/{total}"

    # agreement with the single-stage pose model for the same person (matched by box IoU)
    errors = []
    for d in dets:
        if d["keypoints"] is None:
            continue
        best = max(old, key=lambda o: CascadeDetector._iou(d["box"], o["box"]), default=None)
        if best is None or CascadeDetector._iou(d["box"], best["box"]) < 0.5:
            continue
        both = (d["keypoint_conf"] > 0.5) & (np.asarray(best["keypoint_conf"]) > 0.5)
        if both.any():
            dist = np.linalg.norm(np.asarray(d["keypoints"])[both] - np.asarray(best["keypoints"])[both], axis=1)
            errors.append(float(dist.mean() / max(1.0, d["box"][3] - d["box"][1])))
    row["keypoint_diff_vs_single_stage_pct_of_height"] = round(100 * statistics.mean(errors), 2) if errors else None
    return row


def tracking_stability(a, frame, frames=30):
    # Same scene with a few pixels of jitter: the people and their IDs must not change
    cascade = make_cascade(a)
    ids_per_frame, counts = [], []
    rng = np.random.default_rng(0)
    for _ in range(frames):
        dx, dy = rng.integers(-3, 4, 2)
        shifted = np.roll(frame, (int(dy), int(dx)), axis=(0, 1))
        dets = cascade.detect(shifted, a.tracker, False)
        counts.append(len(dets))
        ids_per_frame.append({d["id"] for d in dets if d["id"] is not None})
    settled = ids_per_frame[5:]
    all_ids = set().union(*settled) if settled else set()
    return {"frames": frames, "people_per_frame": sorted(set(counts)), "distinct_ids_after_warmup": len(all_ids),
            "ids_stable": len(all_ids) == (max(counts[5:]) if counts[5:] else 0)}


def multi_camera(a, frame):
    # N cameras at once: own person model + tracker each, ONE shared pose model.
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    detectors = [make_cascade(a) for _ in range(a.cameras)]
    shared = len({id(d.pose) for d in detectors}) == 1
    for d in detectors:
        d.warmup(frame)
    lat = [[] for _ in detectors]
    stop_at = time.monotonic() + a.seconds

    def run(i):
        n = 0
        while n < a.frames and time.monotonic() < stop_at:
            t = time.perf_counter()
            detectors[i].detect(frame, a.tracker, False)
            lat[i].append((time.perf_counter() - t) * 1000)
            n += 1

    started = time.perf_counter()
    threads = [threading.Thread(target=run, args=(i,)) for i in range(a.cameras)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    wall = time.perf_counter() - started
    flat = [v for per in lat for v in per]
    return {"cameras": a.cameras, "pose_model_shared": shared, "frames_total": len(flat),
            "throughput_fps_total": round(len(flat) / wall, 1),
            "fps_per_camera": round(len(flat) / wall / a.cameras, 1),
            "latency_ms_mean": round(statistics.mean(flat), 1), "latency_ms_p95": round(pct(flat, .95), 1),
            "peak_gpu_mb": None if gpu_mb() is None else round(gpu_mb()),
            "rss_mb": round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1024)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", default=os.getenv("MODEL_PATH", "/opt/cnc/baseline_models/yolo11s.pt"))
    ap.add_argument("--pose", default=os.getenv("HEAD_POSE_MODEL_PATH", "/opt/cnc/baseline_models/yolo11n-pose.pt"))
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--truth", help="JSON {image name: number of people}")
    ap.add_argument("--device", default=0 if torch.cuda.is_available() else "cpu")
    ap.add_argument("--imgsz", type=int, default=int(os.getenv("DETECTION_IMAGE_SIZE", "640")))
    ap.add_argument("--person-conf", dest="person_conf", type=float, default=float(os.getenv("PERSON_CONFIDENCE", "0.35")))
    ap.add_argument("--single-conf", dest="single_conf", type=float, default=float(os.getenv("HEAD_POSE_CONFIDENCE", "0.35")))
    ap.add_argument("--crop-conf", dest="crop_conf", type=float, default=float(os.getenv("POSE_CROP_CONFIDENCE", "0.25")))
    ap.add_argument("--crop-size", dest="crop_size", type=int, default=int(os.getenv("POSE_CROP_IMAGE_SIZE", "320")))
    ap.add_argument("--crop-padding", dest="crop_padding", type=float, default=float(os.getenv("POSE_CROP_PADDING", "0.15")))
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--cameras", type=int, default=0, help="simulate N simultaneous cameras")
    ap.add_argument("--frames", type=int, default=60, help="frames per simulated camera")
    ap.add_argument("--seconds", type=float, default=120, help="time limit for the multi-camera run")
    ap.add_argument("--json", help="write the full report here")
    a = ap.parse_args()
    a.half = a.device != "cpu"

    truth = json.loads(Path(a.truth).read_text()) if a.truth else {}
    images = load_images(a.images)
    if not images:
        sys.exit("no readable images")
    report = {"device": str(a.device), "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "settings": {k: getattr(a, k) for k in ("person_conf", "crop_conf", "crop_size", "crop_padding", "imgsz")}}
    report["images"] = [check_image(a, n, f, truth.get(n)) for n, f in images]
    report["tracking"] = tracking_stability(a, images[0][1])
    if a.cameras:
        report["multi_camera"] = multi_camera(a, images[0][1])
    if torch.cuda.is_available():
        report["peak_gpu_mb_overall"] = round(gpu_mb())
    print(json.dumps(report, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

import logging
import time

import numpy as np
from ultralytics import YOLO

from detection.pose_detector import PoseDetector
from detection.shared import SharedModelCache, file_signature

logger = logging.getLogger(__name__)

_pose_cache = SharedModelCache()


def shared_pose_detector(model_path, device, half, confidence, image_size, keypoint_confidence, keypoint_delta):
    """One pose model for all cameras (it is stateless; calls are serialised by its own lock)."""
    key = (file_signature(model_path), str(device), bool(half), confidence, image_size,
           keypoint_confidence, keypoint_delta)
    return _pose_cache.get(key, lambda: PoseDetector(
        model_path, device, half, confidence, image_size, keypoint_confidence, keypoint_delta))


class CascadeDetector:
    """Two-stage live detector.

    Stage 1: the person model finds and tracks people on the full frame (one instance per camera,
             because the tracker state lives inside it).
    Stage 2: the pose model runs on a crop around each person (one shared instance for all cameras).

    Boxes, track IDs and the person count come only from stage 1. A person whose pose cannot be found
    is still reported (keypoints=None), so a missed pose never removes a person from the count.
    """

    def __init__(self, person_model_path, pose_model_path, device, half,
                 person_confidence, person_image_size,
                 pose_confidence, pose_image_size,
                 keypoint_confidence, keypoint_delta, crop_padding=0.15,
                 min_pose_iou=0.4, share_pose_model=True):
        self.person_model = YOLO(str(person_model_path))
        if self.person_model.task != "detect":
            raise ValueError(f"Person detection requires a YOLO detect model; "
                             f"{person_model_path} is task={self.person_model.task!r}")
        factory = shared_pose_detector if share_pose_model else PoseDetector
        # Loads and validates the pose weights (must be a pose model).
        self.pose = factory(pose_model_path, device, half, pose_confidence, pose_image_size,
                            keypoint_confidence, keypoint_delta)
        self.device = device
        self.half = half
        self.person_confidence = person_confidence
        self.person_image_size = person_image_size
        self.crop_padding = crop_padding
        self.min_pose_iou = min_pose_iou
        self.last_timing = {"person_ms": 0.0, "pose_ms": 0.0, "crops": 0}

    # Same helper as PoseDetector so the worker does not care which detector it has.
    @staticmethod
    def head_down_from_keypoints(keypoints, confidences, person_height, confidence_threshold, keypoint_delta):
        return PoseDetector.is_head_down(keypoints, confidences, person_height,
                                         confidence_threshold, keypoint_delta)

    def warmup(self, frame):
        self.detect(frame, "bytetrack.yaml", False, track=False)

    def detect(self, frame, tracker_config, augment=False, track=True):
        h, w = frame.shape[:2]
        started = time.perf_counter()
        kwargs = dict(classes=[0], conf=self.person_confidence, imgsz=self.person_image_size,
                      device=self.device, half=self.half, augment=augment, verbose=False)
        if track:
            results = self.person_model.track(frame, persist=True, tracker=tracker_config, **kwargs)
        else:
            results = self.person_model.predict(frame, **kwargs)
        person_done = time.perf_counter()
        self.last_timing = {"person_ms": (person_done - started) * 1000.0, "pose_ms": 0.0, "crops": 0}
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(xyxy)
        confs = boxes.conf.cpu().numpy().tolist() if boxes.conf is not None else [0.0] * len(xyxy)

        detections = [{"id": track_id, "box": tuple(float(v) for v in box), "confidence": float(conf),
                       "keypoints": None, "keypoint_conf": None}
                      for box, track_id, conf in zip(xyxy, ids, confs)]

        crops, origins, owners = [], [], []
        for index, det in enumerate(detections):
            x1, y1, x2, y2 = det["box"]
            pad_x = (x2 - x1) * self.crop_padding
            pad_y = (y2 - y1) * self.crop_padding
            cx1, cy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
            cx2, cy2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))
            if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                continue
            crops.append(np.ascontiguousarray(frame[cy1:cy2, cx1:cx2]))
            origins.append((cx1, cy1))
            owners.append(index)
        if not crops:
            return detections

        try:
            pose_results = self.pose.predict_batch(crops)  # one batched call for every person in this frame
        except Exception:
            logger.exception("Pose stage failed; reporting people without keypoints for this frame")
            return detections
        finally:
            self.last_timing["pose_ms"] = (time.perf_counter() - person_done) * 1000.0
            self.last_timing["crops"] = len(crops)

        for result, (cx1, cy1), owner in zip(pose_results, origins, owners):
            self._attach_pose(detections[owner], result, cx1, cy1, self.min_pose_iou)
        self._resolve_shared_poses(detections)
        return detections

    @staticmethod
    def _iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    @classmethod
    def _attach_pose(cls, detection, result, cx1, cy1, min_iou=0.4):
        """Pick the pose instance in the crop that is the tracked person (best box overlap)."""
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return
        px1, py1, px2, py2 = detection["box"]
        person_in_crop = (px1 - cx1, py1 - cy1, px2 - cx1, py2 - cy1)
        pose_boxes = result.boxes.xyxy.cpu().numpy()
        best, best_iou = None, min_iou
        for index, pose_box in enumerate(pose_boxes):
            iou = cls._iou(person_in_crop, pose_box)
            if iou >= best_iou:
                best, best_iou = index, iou
        if best is None:
            return
        points = result.keypoints.xy.cpu().numpy()[best].copy()
        points[:, 0] += cx1
        points[:, 1] += cy1
        conf = (result.keypoints.conf.cpu().numpy()[best]
                if result.keypoints.conf is not None else np.zeros(len(points)))
        pose_box = pose_boxes[best]
        detection["keypoints"] = points
        detection["keypoint_conf"] = conf
        detection["_pose_iou"] = best_iou
        detection["_pose_box"] = (pose_box[0] + cx1, pose_box[1] + cy1, pose_box[2] + cx1, pose_box[3] + cy1)

    @classmethod
    def _resolve_shared_poses(cls, detections, same_pose_iou=0.7):
        """Two people standing close can both overlap the same pose instance (when one of them got no pose).
        A pose belongs to one person only: the better-overlapping person keeps it, the other has none."""
        owners = [d for d in detections if d.get("keypoints") is not None]
        owners.sort(key=lambda d: d["_pose_iou"], reverse=True)
        kept = []
        for det in owners:
            if any(cls._iou(det["_pose_box"], other["_pose_box"]) >= same_pose_iou for other in kept):
                det["keypoints"] = None
                det["keypoint_conf"] = None
            else:
                kept.append(det)
        for det in detections:
            det.pop("_pose_iou", None)
            det.pop("_pose_box", None)

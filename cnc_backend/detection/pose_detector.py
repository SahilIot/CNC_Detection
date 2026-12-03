import threading
from pathlib import Path
from statistics import median
from ultralytics import YOLO

class PoseDetector:
    def __init__(self,
        model_path,device,half,confidence,
        image_size,keypoint_confidence,keypoint_delta,):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO pose model weights not found: {model_path}")
        self.model = YOLO(model_path)
        if self.model.task != "pose":
            raise ValueError(f"Head posture detection requires a YOLO pose model; "
                f"{model_path} is task={self.model.task!r}"
            )
        self.device = device
        self.half = half
        self.confidence = confidence
        self.image_size = image_size
        self.keypoint_confidence = keypoint_confidence
        self.keypoint_delta = keypoint_delta
        # One pose model may serve every camera (see detection/shared.py); its predictor is not thread-safe.
        self.predict_lock = threading.Lock()

    def predict_batch(self, crops, confidence=None, image_size=None):
        with self.predict_lock:
            return self.model.predict(
                crops,
                conf=self.confidence if confidence is None else confidence,
                imgsz=self.image_size if image_size is None else image_size,
                device=self.device, half=self.half, verbose=False)

    def track(self, frame, tracker_config, augment=False):
        return self.model.track(frame,persist=True,
            tracker=tracker_config,classes=[0],
            conf=self.confidence,imgsz=self.image_size,
            device=self.device,half=self.half,
            augment=augment,verbose=False,
        )

    def warmup(self, frame):
        self.model.predict(frame, imgsz=self.image_size, device=self.device,
                           half=self.half, verbose=False)

    def detect(self, frame, tracker_config, augment=False):
        """Single-stage mode (DETECTION_PIPELINE=pose): one pose model finds, tracks and poses people.
        Returns the same list of dicts as CascadeDetector.detect()."""
        results = self.track(frame, tracker_config, augment)
        if not results or len(results) == 0:
            return []
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return []
        xyxy = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else [None] * len(xyxy)
        confs = result.boxes.conf.cpu().numpy().tolist() if result.boxes.conf is not None else [0.0] * len(xyxy)
        points = result.keypoints.xy.cpu().numpy()
        point_conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else None
        return [{"id": track_id, "box": tuple(float(v) for v in box), "confidence": float(conf),
                 "keypoints": points[i],
                 "keypoint_conf": point_conf[i] if point_conf is not None else [0.0] * len(points[i])}
                for i, (box, track_id, conf) in enumerate(zip(xyxy, ids, confs))]

    @staticmethod
    def head_down_from_keypoints(keypoints, confidences, person_height, confidence_threshold, keypoint_delta,):
        return PoseDetector.is_head_down(keypoints,
            confidences,
            person_height,confidence_threshold,
            keypoint_delta,
        )

    @staticmethod
    def is_head_down(keypoints,confidences,person_height,confidence_threshold,keypoint_delta,):
        # COCO pose indices: nose 0, eyes 1-2, ears 3-4.
        if person_height <= 0 or len(keypoints) < 5 or len(confidences) < 5:
            return None
        if confidences[0] < confidence_threshold:
            return None
        visible_head_points = [keypoints[index][1]
            for index in range(1, 5)
            if confidences[index] >= confidence_threshold]
        if not visible_head_points:
            return None
        return (keypoints[0][1] - median(visible_head_points) >= person_height * keypoint_delta)

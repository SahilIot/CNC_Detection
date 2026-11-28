# Image quality checks for collected frames.
from dataclasses import dataclass, field
import cv2
import numpy as np

# Stored image quality results.
@dataclass
class QualityReport:
    ok: bool
    blur: float
    brightness: float
    contrast: float
    lighting: str
    reasons: list = field(default_factory=list)
# Classifies lighting
def lighting_bucket(brightness):
    if brightness < 60:
        return "dark"
    if brightness > 180:
        return "bright"
    return "normal"
# Main image quality checking function
def analyse(frame, blur_threshold=60.0, min_brightness=20.0, max_brightness=240.0, min_contrast=8.0):  
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
        return QualityReport(False, 0.0, 0.0, 0.0, "unknown", ["corrupt or empty frame"])
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = grey.shape[:2]
    if w > 640:
        grey = cv2.resize(grey, (640, max(1, int(h * 640 / w))), interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(grey, cv2.CV_64F).var())
    brightness = float(grey.mean())
    contrast = float(grey.std())
    reasons = []
    if blur < blur_threshold:
        reasons.append(f"blurry (sharpness {blur:.0f} < {blur_threshold:.0f})")
    if brightness < min_brightness:
        reasons.append(f"too dark (brightness {brightness:.0f})")
    if brightness > max_brightness:
        reasons.append(f"overexposed (brightness {brightness:.0f})")
    if contrast < min_contrast:
        reasons.append(f"low contrast ({contrast:.1f}); possibly a blank or frozen frame")
    return QualityReport(not reasons, blur, brightness, contrast, lighting_bucket(brightness), reasons)

def load_image(path):
    # Read an image safely; returns None for missing/corrupt files.
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        return None
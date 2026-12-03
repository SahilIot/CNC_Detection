import sys, types, tempfile, numpy as np, pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSE_FILE = Path(tempfile.mkdtemp()) / "pose.pt"

# ---- fake ultralytics ----
class T:  # tensor-like
    def __init__(s, a): s.a = np.asarray(a)
    def cpu(s): return s
    def numpy(s): return s.a
    def int(s): return s
    def tolist(s): return s.a.tolist()
class Boxes:
    def __init__(s, xyxy, conf, ids=None):
        s.xyxy, s.conf = T(xyxy), T(conf); s.id = T(ids) if ids is not None else None
    def __len__(s): return len(s.xyxy.a)
class Kp:
    def __init__(s, xy, conf): s.xy, s.conf = T(xy), T(conf)
class Res:
    def __init__(s, boxes=None, kp=None): s.boxes, s.keypoints = boxes, kp

class FakePerson:
    task = "detect"
    def __init__(s, *a, **k): s.calls = []
    def track(s, frame, **k): s.calls.append(("track", k)); return [Res(Boxes(s.boxes, s.confs, s.ids))]
    def predict(s, frame, **k): return s.track(frame, **k)
class FakePose:
    task = "pose"
    def __init__(s, *a, **k): s.crops = []
    def predict(s, crops, **k):
        s.crops = [c.shape for c in crops]
        return [s.fn(i, c) for i, c in enumerate(crops)]

models = {}
def YOLO(path):
    return models[str(path)]

try:
    import ultralytics  # noqa: F401  (real package present, e.g. in the image: leave it untouched)
except ImportError:
    _stub = types.ModuleType("ultralytics"); _stub.YOLO = YOLO; sys.modules["ultralytics"] = _stub

POSE_FILE.write_bytes(b"x")
sys.path.insert(0, str(ROOT))
from detection import cascade_detector as _cd, pose_detector as _pd  # noqa: E402
from detection.cascade_detector import CascadeDetector  # noqa: E402


@pytest.fixture(autouse=True)
def _stand_in_models(monkeypatch):
    monkeypatch.setattr(_cd, "YOLO", YOLO)
    monkeypatch.setattr(_pd, "YOLO", YOLO)
    models.clear()


def _stub_if_missing(name, attrs):
    """Stand in for a backend module only when it cannot be imported (workspace without the full project)."""
    import importlib
    try:
        importlib.import_module(name)
    except Exception:
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m

def make(person, pose):
    models["person.pt"], models[str(POSE_FILE)] = person, pose
    return CascadeDetector("person.pt", str(POSE_FILE), "cpu", False, 0.4, 640, 0.25, 320,
                           0.25, 0.05, crop_padding=0.1)

def kp17(x, y):  # all points at x,y
    return np.tile([x, y], (17, 1)).astype(float)

def test_crop_offsets_and_best_match():
    person = FakePerson(); person.boxes=[[100,100,200,300],[400,50,480,250]]; person.confs=[0.9,0.5]; person.ids=[7,8]
    pose = FakePose()
    def fn(i, crop):
        if i == 0:   # crop origin = (90,80); person box in crop = (10,20,110,220)
            # a neighbour box (poor overlap) + the right person; right person has nose at (50,40) crop coords
            return Res(Boxes([[0,0,8,12],[10,20,110,220]],[0.9,0.8]), Kp(np.stack([kp17(1,1), kp17(50,40)]), np.ones((2,17))*0.9))
        return Res(Boxes(np.zeros((0,4)),[]), None)  # person 2: no pose
    pose.fn = fn
    det = make(person, pose).detect(np.zeros((400,640,3),np.uint8), "bytetrack.yaml")
    assert [d["id"] for d in det] == [7, 8]
    assert det[0]["keypoints"][0].tolist() == [140.0, 120.0]      # 50+90, 40+80: mapped to full frame
    assert det[1]["keypoints"] is None                              # still reported, just no pose
    assert person.calls[0][0] == "track" and person.calls[0][1]["classes"] == [0]

def test_no_people_skips_pose():
    person = FakePerson(); person.boxes=np.zeros((0,4)); person.confs=[]; person.ids=None
    pose = FakePose(); pose.fn = lambda i,c: None
    assert make(person, pose).detect(np.zeros((100,100,3),np.uint8), "t") == [] and pose.crops == []

def test_pose_failure_keeps_people():
    person = FakePerson(); person.boxes=[[10,10,60,90]]; person.confs=[0.8]; person.ids=None
    pose = FakePose()
    def boom(i,c): raise RuntimeError("cuda oom")
    pose.fn = boom
    det = make(person, pose).detect(np.zeros((200,200,3),np.uint8), "t")
    assert len(det) == 1 and det[0]["id"] is None and det[0]["keypoints"] is None

def test_crop_clipped_to_frame():
    person = FakePerson(); person.boxes=[[0,0,50,100]]; person.confs=[0.8]; person.ids=[1]
    pose = FakePose(); pose.fn = lambda i,c: Res(None,None)
    make(person, pose).detect(np.zeros((120,160,3),np.uint8), "t")
    assert pose.crops[0][0] <= 120 and pose.crops[0][1] <= 160

def test_worker_extract_persons_and_head_down():
    for name, attrs in (("cv2", {}), ("zones", {}), ("zones.zone_manager", {"ZoneManager": object}),
                        ("safety", {}), ("safety.rules", {"SafetyRules": object}),
                        ("display", {}), ("display.renderer", {"Renderer": object})):
        _stub_if_missing(name, attrs)
    from camera.worker import CameraWorker
    w = CameraWorker.__new__(CameraWorker)
    w.head_down_states = {}
    w.config = types.SimpleNamespace(head_pose_keypoint_confidence=0.25, head_pose_keypoint_delta=0.05,
        head_pose_hold_seconds=1.5, track_grace_seconds=1.5, zone_margin_px=60)
    w.zones = []
    w.zone_manager = types.SimpleNamespace(person_zone=lambda *a: None)
    w.pose_detector = CascadeDetector
    k = kp17(100, 100); k[0] = [100, 200]          # nose 100px below eyes/ears -> head down
    c = np.ones(17) * 0.9
    dets = [{"id": 3, "box": (50,50,150,350), "confidence": .9, "keypoints": k, "keypoint_conf": c},
            {"id": None, "box": (300,50,380,300), "confidence": .6, "keypoints": None, "keypoint_conf": None}]
    ps = w._extract_persons(dets, 10.0)
    assert ps[0]["head_down"] is True and len(ps[0]["pose_keypoints"]) == 17
    assert ps[1]["id"] == -2 and ps[1]["head_down"] is False and ps[1]["pose_keypoints"] == []


# ------------------------------------------------------------------ sharing / neighbours (stand-ins)
def test_pose_model_is_shared_between_cameras_and_reloaded_when_the_file_changes():
    import gc
    from detection import cascade_detector as cd
    person = FakePerson(); person.boxes = np.zeros((0, 4)); person.confs = []; person.ids = None
    pose = FakePose()
    a, b = make(person, pose), make(person, pose)
    assert a.pose is b.pose                                   # one pose model for both cameras
    POSE_FILE.write_bytes(b"xyz-new-weights")   # deployment swaps the file in place
    models[str(POSE_FILE)] = FakePose()
    c = make(person, models[str(POSE_FILE)])
    assert c.pose is not a.pose                               # never served stale
    del a, b, c; gc.collect()
    assert len(cd._pose_cache) == 0


def test_two_close_people_never_share_one_pose():
    # Person B got no pose of its own; B's box overlaps A's pose. B must not inherit A's keypoints.
    person = FakePerson(); person.boxes = [[100, 50, 200, 300], [150, 60, 250, 310]]; person.confs = [.9, .8]; person.ids = [1, 2]
    pose = FakePose()
    def fn(i, crop):
        # only A has a pose; both crops contain it (crop origins differ, so coordinates are crop-relative)
        ox, oy = (100 - 10, 50 - 25) if i == 0 else (150 - 10, 60 - 25)
        a_box = np.array([[100 - ox, 50 - oy, 200 - ox, 300 - oy]], float)
        return Res(Boxes(a_box, [0.9]), Kp(np.tile(a_box[0, :2], (1, 17, 1)) + 5, np.ones((1, 17)) * .9))
    pose.fn = fn
    det = make(person, pose).detect(np.zeros((400, 640, 3), np.uint8), "t")
    assert det[0]["keypoints"] is not None and det[1]["keypoints"] is None
    assert not any(k.startswith("_") for d in det for k in d)          # no private keys leak out


def test_stage_timing_is_reported():
    person = FakePerson(); person.boxes = [[10, 10, 60, 90]]; person.confs = [.8]; person.ids = [1]
    pose = FakePose(); pose.fn = lambda i, c: Res(None, None)
    d = make(person, pose); d.detect(np.zeros((200, 200, 3), np.uint8), "t")
    assert d.last_timing["crops"] == 1 and d.last_timing["person_ms"] >= 0 and d.last_timing["pose_ms"] >= 0

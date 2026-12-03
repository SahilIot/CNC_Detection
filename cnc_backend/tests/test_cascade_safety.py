"""Safety behaviour with cascade output, using the REAL SafetyRules (not changed by the cascade)."""
import sys, types
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safety.rules import SafetyRules  # noqa: E402


class Events:
    def __init__(self): self.logged = []
    def log(self, camera, t, kind, ids, details): self.logged.append((kind, t)); return f"ts{t}"


def cfg(**kw):
    c = dict(multiple_person_limit_seconds=120, multiple_person_cooldown_seconds=1800, absence_limit_seconds=300,
             track_grace_seconds=1.5, inside_grace_seconds=2.5, track_id_switch_max_seconds=10.0,
             track_id_switch_center_ratio=1.0, track_id_switch_iou_threshold=0.10,
             duplicate_iou_threshold=0.65, duplicate_center_ratio=0.25, head_down_violation_seconds=120,
             allowed_people_per_zone=1, default_allowed_people=1)
    c.update(kw); return types.SimpleNamespace(**c)


def person(pid, x=100, head_down=True, phone=True, keypoints=True, zone=0):
    return {"id": pid, "x1": x, "y1": 100, "x2": x + 80, "y2": 300, "zone": zone, "confidence": .9,
            "head_down": head_down, "phone_detected": phone, "phone_boxes": [],
            "pose_keypoints": [(0, 0, 1)] * 17 if keypoints else []}


def run(rules, frames):
    out = []
    for t, persons in frames:
        out += rules.update(persons, float(t), 1)[2]
    return out


def make_rules():
    ev = Events(); return SafetyRules("cam", 1, ev, cfg()), ev


def test_person_without_pose_is_still_counted_inside_the_zone():
    rules, _ = make_rules()
    _, inside, _ = rules.update([person(1, keypoints=False, head_down=False, phone=False)], 0.0, 1)
    assert inside[0] == {1} and rules.number_inside == 1          # the count never depends on the pose


def test_two_people_over_limit_are_both_counted_without_any_pose():
    rules, ev = make_rules()
    frames = [(t, [person(1, 100, False, False, False), person(2, 400, False, False, False)]) for t in range(0, 130)]
    run(rules, frames)
    assert any(kind == "PEOPLE_OVER_ALLOWED_LIMIT" for kind, _ in ev.logged) or rules.multiple_logged[0]


def test_sustained_head_down_with_phone_still_raises_the_violation():
    rules, ev = make_rules()
    events = run(rules, [(t, [person(1)]) for t in range(0, 125)])
    assert [e["event_type"] for e in events] == ["HEAD_DOWN_PHONE_VIOLATION"]


def test_violation_survives_a_tracker_id_switch():
    rules, ev = make_rules()
    frames = [(t, [person(1 if t < 60 else 9)]) for t in range(0, 125)]
    events = run(rules, frames)
    assert [e["event_type"] for e in events] == ["HEAD_DOWN_PHONE_VIOLATION"]


def test_unknown_pose_is_not_reported_as_a_violation():
    rules, _ = make_rules()
    frames = [(t, [person(1, head_down=False, keypoints=False)]) for t in range(0, 200)]
    assert run(rules, frames) == []


def test_tracking_loss_resets_the_timer_instead_of_inventing_a_violation():
    rules, _ = make_rules()
    frames = [(t, [person(1)]) for t in range(0, 100)]
    frames += [(t, []) for t in range(100, 106)]                  # tracker lost them for 6 s
    frames += [(t, [person(1)]) for t in range(106, 140)]         # 100 s + 34 s but not continuous
    assert run(rules, frames) == []


def test_pose_dropout_longer_than_hold_resets_the_head_down_timer():
    """KNOWN LIMITATION, documented not fixed: unknown pose is held for HEAD_POSE_HOLD_SECONDS, then counts as
    'not head-down' and restarts the 120 s timer (existing behaviour, unchanged by the cascade)."""
    from camera.worker import CameraWorker
    import importlib
    for name, attrs in (("cv2", {}), ("zones", {}), ("zones.zone_manager", {"ZoneManager": object}),
                        ("display", {}), ("display.renderer", {"Renderer": object})):
        try:
            importlib.import_module(name)
        except Exception:   # workspace without the full project: stand in for the module
            m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
    from detection.cascade_detector import CascadeDetector
    w = CameraWorker.__new__(CameraWorker); w.head_down_states = {}
    w.config = cfg(head_pose_keypoint_confidence=0.25, head_pose_keypoint_delta=0.05, head_pose_hold_seconds=1.5, zone_margin_px=60)
    w.zones = []; w.zone_manager = types.SimpleNamespace(person_zone=lambda *a: 0); w.pose_detector = CascadeDetector
    k = np.tile([100.0, 100.0], (17, 1)); k[0] = [100, 200]; c = np.ones(17) * .9
    known = {"id": 1, "box": (50, 50, 150, 350), "confidence": .9, "keypoints": k, "keypoint_conf": c}
    unknown = {"id": 1, "box": (50, 50, 150, 350), "confidence": .9, "keypoints": None, "keypoint_conf": None}
    assert w._extract_persons([known], 0.0)[0]["head_down"] is True
    assert w._extract_persons([unknown], 1.0)[0]["head_down"] is True      # held for 1.5 s
    assert w._extract_persons([unknown], 2.0)[0]["head_down"] is False     # then unknown == not head-down

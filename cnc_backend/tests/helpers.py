"""Shared helpers that create approved, annotated images directly."""
import json

import cv2

from conftest import textured_frame
from continuous_learning.collector import insert_annotation
from continuous_learning.db import utc_now


def kp_list(x1, y1, x2, y2):
    pts = []
    for i in range(17):
        pts.append([x1 + (x2 - x1) * ((i % 5) + 1) / 6, y1 + (y2 - y1) * ((i // 5) + 1) / 5, 2, 0.9])
    return pts


def add_image(db, storage, camera_id, session_key, seed, status="approved", w=320, h=240,
              with_phone=True, with_pose=True, lighting="normal"):
    frame = textured_frame(seed, w, h)
    # A bright "person" rectangle and a dark "phone" so tiny training runs have signal.
    cv2.rectangle(frame, (60, 40), (140, 220), (240, 240, 240), -1)
    cv2.rectangle(frame, (90, 100), (110, 130), (10, 10, 10), -1)
    rel = f"images/{camera_id}/{seed:05d}.jpg"
    path = storage / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), frame)
    now = utc_now()
    with db.connect() as conn:
        cur = conn.execute(
            """INSERT INTO images (camera_id, captured_at, session_key, path, width, height, reason,
                   triggers, phash, lighting, size_bytes, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'routine', '[]', ?, ?, ?, ?, ?)""",
            (camera_id, now, session_key, rel, w, h, f"{seed:016x}", lighting,
             path.stat().st_size, status, now))
        image_id = cur.lastrowid
        insert_annotation(conn, image_id, {"task": "person", "class_id": 0, "box": [60, 40, 140, 220]}, "human", now)
        if with_pose:
            insert_annotation(conn, image_id, {"task": "pose", "class_id": 0, "box": [60, 40, 140, 220],
                                               "keypoints": kp_list(60, 40, 140, 220)}, "human", now)
        if with_phone:
            insert_annotation(conn, image_id, {"task": "phone", "class_id": 67, "box": [90, 100, 110, 130]},
                              "human", now)
    return image_id


def seed_sessions(db, storage, sessions=12, per_session=3, start_seed=0):
    ids = []
    seed = start_seed
    for s in range(sessions):
        for _ in range(per_session):
            ids.append(add_image(db, storage, f"cam{s % 3}", f"cam{s % 3}|2026-11-{(s % 28) + 1:02d}|{s % 6:02d}",
                                 seed))
            seed += 1
    return ids


def load_json(value):
    return json.loads(value) if isinstance(value, str) else value

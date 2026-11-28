
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

TASKS = ("person", "phone", "pose")

# Each migration is (version, [statements]). Never edit an applied migration;
# append a new one instead.
MIGRATIONS = [
    (1, [
        """CREATE TABLE images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id TEXT NOT NULL,
            captured_at TEXT NOT NULL,
            session_key TEXT NOT NULL,
            path TEXT NOT NULL UNIQUE,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            reason TEXT NOT NULL CHECK(reason IN ('routine','uncertain','manual')),
            triggers TEXT NOT NULL DEFAULT '[]',
            phash TEXT NOT NULL,
            blur REAL, brightness REAL, contrast REAL,
            lighting TEXT,
            size_bytes INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK(status IN ('pending','approved','rejected','corrupt')),
            reviewed_by TEXT, reviewed_at TEXT, review_note TEXT,
            created_at TEXT NOT NULL
        )""",
        "CREATE INDEX idx_images_status ON images(status)",
        "CREATE INDEX idx_images_camera_time ON images(camera_id, captured_at)",
        """CREATE TABLE annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            task TEXT NOT NULL CHECK(task IN ('person','phone','pose')),
            class_id INTEGER NOT NULL,
            x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
            confidence REAL,
            keypoints TEXT,
            source TEXT NOT NULL CHECK(source IN ('model','human')),
            model_version TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""",
        "CREATE INDEX idx_annotations_image ON annotations(image_id)",
        """CREATE TABLE annotation_approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            action TEXT NOT NULL CHECK(action IN ('approve','reject','reopen')),
            actor TEXT NOT NULL,
            note TEXT,
            annotation_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE camera_settings (
            camera_id TEXT PRIMARY KEY,
            collection_enabled INTEGER NOT NULL DEFAULT 1,
            routine_interval REAL,
            max_per_hour INTEGER,
            updated_at TEXT NOT NULL
        )""",
        """CREATE TABLE dataset_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task TEXT NOT NULL,
            version INTEGER NOT NULL,
            path TEXT NOT NULL,
            stats TEXT NOT NULL DEFAULT '{}',
            notes TEXT,
            created_by TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(task, version)
        )""",
        """CREATE TABLE dataset_items (
            dataset_version_id INTEGER NOT NULL REFERENCES dataset_versions(id) ON DELETE CASCADE,
            image_id INTEGER,
            source TEXT NOT NULL,
            split TEXT NOT NULL CHECK(split IN ('train','val','test')),
            file_name TEXT NOT NULL
        )""",
        """CREATE TABLE training_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN
                ('queued','running','completed','failed','stopped','interrupted')),
            dataset_version_id INTEGER REFERENCES dataset_versions(id),
            base_model_path TEXT,
            config TEXT NOT NULL DEFAULT '{}',
            run_after TEXT,
            run_dir TEXT,
            pid INTEGER,
            progress TEXT NOT NULL DEFAULT '{}',
            candidate_version_id INTEGER,
            error TEXT,
            resume_count INTEGER NOT NULL DEFAULT 0,
            created_by TEXT,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT
        )""",
        """CREATE TABLE training_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER NOT NULL REFERENCES training_jobs(id) ON DELETE CASCADE,
            epoch INTEGER NOT NULL,
            metrics TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE model_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task TEXT NOT NULL,
            version INTEGER NOT NULL,
            path TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN
                ('production','candidate','approved','rejected','archived')),
            sha256 TEXT,
            training_job_id INTEGER,
            dataset_version_id INTEGER,
            train_config TEXT NOT NULL DEFAULT '{}',
            validation TEXT,
            validation_passed INTEGER,
            validation_report_path TEXT,
            previous_version_id INTEGER,
            approved_by TEXT, approved_at TEXT,
            deployed_at TEXT,
            notes TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(task, version)
        )""",
        """CREATE TABLE model_approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_version_id INTEGER NOT NULL REFERENCES model_versions(id),
            action TEXT NOT NULL CHECK(action IN ('approve','reject')),
            actor TEXT NOT NULL,
            reason TEXT,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE deployment_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task TEXT NOT NULL,
            from_version_id INTEGER,
            to_version_id INTEGER,
            action TEXT NOT NULL CHECK(action IN ('bootstrap','deploy','rollback','auto_restore')),
            actor TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('success','failed')),
            detail TEXT,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            target TEXT,
            detail TEXT,
            created_at TEXT NOT NULL
        )""",
    ]),
]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LearningDB:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate_lock = threading.Lock()
        self.migrate()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def schema_version(self):
        with self.connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return row["v"] or 0

    def migrate(self):
        """Apply pending migrations, each inside its own transaction."""
        with self._migrate_lock:
            with self.connect() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
            current = self.schema_version()
            for version, statements in MIGRATIONS:
                if version <= current:
                    continue
                # isolation_level=None: we control the transaction explicitly,
                # so DDL and the version row commit or roll back together.
                conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    # Another process (e.g. a training job) may have applied it
                    # while we waited for the write lock.
                    if conn.execute(
                        "SELECT 1 FROM schema_migrations WHERE version = ?", (version,)
                    ).fetchone():
                        conn.execute("ROLLBACK")
                        continue
                    for statement in statements:
                        conn.execute(statement)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (version, utc_now()),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
                finally:
                    conn.close()

    # -- helpers 
    def audit(self, actor, action, target=None, detail=None, conn=None):
        values = (actor or "system", action, target,
                  json.dumps(detail, default=str) if detail is not None else None, utc_now())
        sql = "INSERT INTO audit_log (actor, action, target, detail, created_at) VALUES (?, ?, ?, ?, ?)"
        if conn is not None:
            conn.execute(sql, values)
        else:
            with self.connect() as own:
                own.execute(sql, values)

    def audit_entries(self, limit=200):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [row_dict(r, json_fields=("detail",)) for r in rows]


def row_dict(row, json_fields=()):
    if row is None:
        return None
    data = dict(row)
    for field in json_fields:
        if data.get(field):
            try:
                data[field] = json.loads(data[field])
            except (TypeError, json.JSONDecodeError):
                pass
    return data

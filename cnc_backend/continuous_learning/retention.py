# Data retention/ automatic cleanup module
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def cleanup(db, storage_dir, cfg, now=None, actor="system"):
    now = now or datetime.now(timezone.utc)
    storage_dir = Path(storage_dir).resolve()
    policies = {
        "pending": cfg.retention_pending_days,
        "rejected": cfg.retention_rejected_days,
        "approved": cfg.retention_approved_days,
        "corrupt": 1,
    }
    deleted = {}
    for status, days in policies.items():
        if not days or days <= 0:
            continue
        cutoff = (now - timedelta(days=days)).isoformat()
        with db.connect() as conn:
            rows = conn.execute(
                "SELECT id, path FROM images WHERE status = ? AND captured_at < ?", (status, cutoff)
            ).fetchall()
            for row in rows:
                path = (storage_dir / row["path"]).resolve()
                if storage_dir in path.parents:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        logger.warning("Could not delete %s", path)
                conn.execute("DELETE FROM images WHERE id = ?", (row["id"],))
            if rows:
                db.audit(actor, "retention.cleanup", status,
                         {"deleted": len(rows), "older_than_days": days}, conn=conn)
        deleted[status] = len(rows)
    # Remove empty day folders.
    images_dir = storage_dir / "images"
    if images_dir.is_dir():
        for folder in sorted(images_dir.glob("*/*"), reverse=True):
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
    return deleted

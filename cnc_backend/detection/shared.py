"""Share one loaded model between all cameras instead of loading a copy per camera.

With 11-20 cameras a per-camera copy of every model multiplies GPU memory. Stateless models (pose, phone)
are loaded once and shared; the person model keeps one copy per camera because its tracker lives inside it.
A cached model is dropped automatically once no camera uses it (weak references), and the key contains the
file's modification time and size, so a model swapped in at the same path by a deployment is reloaded, never
served stale.
"""
import threading
import weakref
from pathlib import Path


def file_signature(path):
    p = Path(path)
    stat = p.stat()  # FileNotFoundError for a missing model, like the detectors' own checks
    return (str(p.resolve()), stat.st_mtime_ns, stat.st_size)


class SharedModelCache:
    def __init__(self):
        self._items = weakref.WeakValueDictionary()
        self._lock = threading.Lock()

    def get(self, key, factory):
        with self._lock:
            item = self._items.get(key)
            if item is None:
                item = factory()
                self._items[key] = item
            return item

    def __len__(self):
        return len(self._items)

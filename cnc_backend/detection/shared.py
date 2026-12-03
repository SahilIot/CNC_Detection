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

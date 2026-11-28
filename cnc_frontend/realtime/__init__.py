"""Dashboard side of the real-time status stream (browser <-> dashboard <-> backend)."""
from .manager import ClientManager
from .relay import BackendRelay, apply_event, create_realtime_router

__all__ = ["ClientManager", "BackendRelay", "apply_event", "create_realtime_router"]

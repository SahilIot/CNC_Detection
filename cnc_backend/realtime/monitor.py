# This module decided what information should be sent, when it should be sent and whether anything has changed
import json
import logging
import threading
import time

logger = logging.getLogger(__name__)

PHONE_VIOLATION = "HEAD_DOWN_PHONE_VIOLATION"
MAX_JOBS = 10  # training jobs included in snapshots


def _same(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


class StatusMonitor:
    def __init__(self, hub, get_workers, get_learning, interval=0.5, learning_interval=1.0,
                 hardware_interval=5.0, diagnostics_interval=2.0, get_loop_lag=None):
        self.hub = hub
        self.get_workers = get_workers      # callable() -> list[CameraWorker]
        self.get_learning = get_learning    # callable() -> learning services namespace or None
        self.interval = interval
        self.learning_interval = learning_interval
        self.hardware_interval = hardware_interval
        self._stop_event = threading.Event()
        self._wake = threading.Event()
        self._prev = {}                     # (group, id) -> last published payload
        self._prev_lock = threading.Lock()
        self.diagnostics_interval = diagnostics_interval
        self.get_loop_lag = get_loop_lag    # callable() -> (current_ms, recent_max_ms) or None
        self._diagnostics_due = 0.0
        self._learning_due = 0.0
        self._hardware_due = 0.0
        self._thread = None

    # control 
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="realtime-monitor", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def poke(self):
        self._wake.set()

    #  sampling: cameras 
    @staticmethod
    def sample_camera(worker):
        running = bool(worker.is_alive() and worker.running)
        reader = worker.reader
        connected = bool(running and reader is not None and getattr(reader, "connected", True)
                         and not reader.stop_event.is_set())
        error = str(worker.error) if getattr(worker, "error", None) else None
        zones = []
        safety = worker.safety
        if safety is not None:
            counts = list(safety.current_zone_counts)
            allowed = list(safety.allowed_people_per_zone)
            for index, present in enumerate(counts):
                violation = safety.violation_status(index)
                zones.append({
                    "zone": index + 1,
                    "present": int(present),
                    "allowed": allowed[index] if index < len(allowed) else 0,
                    "violation": violation,
                })
        phone_ids = []
        # Never wait on the inference thread: if it holds the lock, reuse the last value.
        if worker.state_lock.acquire(blocking=False):
            try:
                phone_ids = sorted(int(p["id"]) for p in worker.latest_persons if p.get("phone_detected"))
            finally:
                worker.state_lock.release()
        else:
            phone_ids = None
        return {
            "machine": {"online": running, "running": running, "last_error": error},
            "camera": {"connected": connected},
            "person": {"people_inside": sum(z["present"] for z in zones), "zones": zones},
            "phone": {"phones_detected": len(phone_ids) if phone_ids is not None else None,
                      "track_ids": phone_ids},
        }

    def sample_cameras(self):
        result = {}
        for worker in self.get_workers():
            try:
                result[worker.camera_id] = self.sample_camera(worker)
            except Exception:
                logger.debug("Could not sample %s", getattr(worker, "camera_id", "?"), exc_info=True)
        return result

    #  sampling: learning 
    @staticmethod
    def _job_summary(job):
        progress = job.get("progress") or {}
        metrics = progress.get("metrics") or {}
        return {
            "id": job["id"], "task": job["task"], "status": job["status"], "error": job.get("error"),
            "epoch": progress.get("epoch", 0),
            "epochs": progress.get("epochs") or (job.get("config") or {}).get("epochs"),
            "stage": progress.get("stage"), "device": progress.get("device"),
            "batch": progress.get("batch"), "amp": progress.get("amp"),
            "gpu_memory_mb": progress.get("gpu_memory_mb"),
            "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            "dataset_version_id": job.get("dataset_version_id"),
            "candidate_version_id": job.get("candidate_version_id"),
            "created_at": job.get("created_at"), "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
        }

    @staticmethod
    def _version_summary(version):
        return {
            "id": version["id"], "task": version["task"], "version": version["version"],
            "status": version["status"], "state": version.get("state"),
            "state_label": version.get("state_label"),
            "validation_passed": version.get("validation_passed"),
            "approved_by": version.get("approved_by"),
            "deployed_at": version.get("deployed_at"),
        }

    def sample_learning(self, services):
        if services is None or getattr(services, "db", None) is None:
            return None
        jobs = [self._job_summary(j) for j in services.trainer.list(limit=MAX_JOBS)]
        versions = [self._version_summary(v) for v in services.registry.versions()]
        history = services.registry.history(limit=1)
        with services.db.connect() as conn:
            totals = {r["status"]: r["n"] for r in conn.execute(
                "SELECT status, COUNT(*) AS n FROM images GROUP BY status")}
        production = {v["task"]: v["id"] for v in versions if v["status"] == "production"}
        return {
            "training": {"jobs": {str(j["id"]): j for j in jobs},
                         "running_job_id": next((j["id"] for j in jobs if j["status"] == "running"), None)},
            "models": {"versions": {str(v["id"]): v for v in versions}, "production": production,
                       "last_deployment_id": history[0]["id"] if history else None,
                       "last_deployment": history[0] if history else None},
            "collection": {"total": sum(totals.values()), "pending": totals.get("pending", 0),
                           "approved": totals.get("approved", 0), "rejected": totals.get("rejected", 0),
                           "corrupt": totals.get("corrupt", 0)},
        }

    #  snapshot (new / resyncing clients) 
    def sample_video(self):
        """Per-camera video pipeline timings (frame age, inference/encode time, drops, ...)."""
        lag = None
        if self.get_loop_lag is not None:
            try:
                lag = self.get_loop_lag()
            except Exception:
                lag = None
        result = {}
        for worker in self.get_workers():
            diag = getattr(worker, "diagnostics", None)
            if diag is None:
                continue
            try:
                data = diag()
            except Exception:
                logger.debug("Could not read diagnostics of %s", getattr(worker, "camera_id", "?"), exc_info=True)
                continue
            if lag is not None:
                data["loop_lag_ms"], data["loop_lag_max_ms"] = lag
            result[worker.camera_id] = data
        return result

    def _emit_video(self):
        for camera_id, data in self.sample_video().items():
            self.hub.publish("video_diagnostics", data, camera_id=camera_id)

    def snapshot(self):
        cameras = self.sample_cameras()
        data = {"cameras": cameras, "backend": {"online": True}, "video": self.sample_video()}
        try:
            learning = self.sample_learning(self.get_learning())
        except Exception:
            logger.debug("Could not sample learning state for snapshot", exc_info=True)
            learning = None
        if learning:
            data.update(learning)
            data["hardware"] = self._hardware_snapshot(learning["training"]["running_job_id"])
        return data

    @staticmethod
    def _hardware_snapshot(running_job_id):
        if running_job_id is None:
            return None
        try:
            from continuous_learning import hardware
            return hardware.gpu_stats()
        except Exception:
            return None

    #  diffing 
    def _changed(self, key, value):
        with self._prev_lock:
            if key in self._prev and _same(self._prev[key], value):
                return False
            self._prev[key] = value
            return True

    def _emit_camera_changes(self, cameras):
        publish = self.hub.publish
        for camera_id, state in cameras.items():
            previous_running = self._prev.get(("machine", camera_id), {}).get("running")
            for group, type_ in (("machine", "machine_status"), ("camera", "camera_status"),
                                 ("person", "person_detection"), ("phone", "phone_detection")):
                value = state[group]
                if group == "phone" and value["phones_detected"] is None:
                    continue  # inference thread was busy; keep the previous value
                if self._changed((group, camera_id), value):
                    publish(type_, value, camera_id=camera_id)
            machine = state["machine"]
            if previous_running is not None and previous_running != machine["running"]:
                if machine["running"]:
                    publish("monitoring_status", {"state": "started", "running": True,
                                                  "last_error": None}, camera_id=camera_id)
                else:
                    publish("monitoring_status",
                            {"state": "error" if machine["last_error"] else "stopped", "running": False,
                             "last_error": machine["last_error"]}, camera_id=camera_id)
            elif previous_running is None and machine["running"]:
                publish("monitoring_status", {"state": "started", "running": True, "last_error": None},
                        camera_id=camera_id)
        # A worker that disappeared from the registry is offline.
        gone = [key for key in list(self._prev) if key[0] == "machine" and key[1] not in cameras]
        for _, camera_id in gone:
            if self._prev[("machine", camera_id)].get("running"):
                offline = {"online": False, "running": False, "last_error": None}
                self._prev[("machine", camera_id)] = offline
                self.hub.publish("machine_status", offline, camera_id=camera_id)

    def _emit_learning_changes(self, learning):
        publish = self.hub.publish
        training = learning["training"]
        for job_id, job in training["jobs"].items():
            key = ("job", job_id)
            with self._prev_lock:
                previous = self._prev.get(key)
                self._prev[key] = job
            if previous is not None and _same(previous, job):
                continue
            if previous is None and job["status"] in ("completed", "failed", "stopped", "interrupted"):
                continue  # old finished job seen for the first time; nothing changed
            publish("training_status", dict(job, previous_status=(previous or {}).get("status")))
        for version_id, version in learning["models"]["versions"].items():
            key = ("version", version_id)
            with self._prev_lock:
                previous = self._prev.get(key)
                self._prev[key] = version
            if previous is not None and _same(previous, version):
                continue
            publish("model_status", dict(version, previous_status=(previous or {}).get("status"),
                                         previous_state=(previous or {}).get("state")))
        deployment_id = learning["models"]["last_deployment_id"]
        with self._prev_lock:
            seen = ("deployment", 0) in self._prev
            previous_deployment = self._prev.get(("deployment", 0))
            self._prev[("deployment", 0)] = deployment_id
        if seen and deployment_id != previous_deployment:
            publish("model_deployment", learning["models"]["last_deployment"])
        if self._changed(("collection", 0), learning["collection"]):
            publish("collection_status", learning["collection"])

    def _emit_hardware(self, learning):
        running = learning["training"]["running_job_id"] if learning else None
        if running is None:
            with self._prev_lock:
                self._prev.pop(("hardware", 0), None)
            return
        stats = self._hardware_snapshot(running)
        if stats is not None and self._changed(("hardware", 0), stats):
            self.hub.publish("training_hardware", stats)

    #  main loop 
    def prime(self):
        for camera_id, state in self.sample_cameras().items():
            for group in ("machine", "camera", "person", "phone"):
                self._prev[(group, camera_id)] = state[group]
        try:
            learning = self.sample_learning(self.get_learning())
        except Exception:
            learning = None
        if learning:
            for job_id, job in learning["training"]["jobs"].items():
                self._prev[("job", job_id)] = job
            for version_id, version in learning["models"]["versions"].items():
                self._prev[("version", version_id)] = version
            self._prev[("deployment", 0)] = learning["models"]["last_deployment_id"]
            self._prev[("collection", 0)] = learning["collection"]

    def _run(self):
        try:
            self.prime()
        except Exception:
            logger.exception("Realtime monitor could not read the initial state")
        while not self._stop_event.is_set():
            self._wake.wait(self.interval)
            self._wake.clear()
            if self._stop_event.is_set():
                break
            try:
                if self.hub.client_count == 0:
                    # Nobody is listening: do no work. The baseline is kept, so the first
                    # tick after a client connects publishes (at worst) a redundant diff,
                    # never a missing one.
                    self._wake.wait(1.0)
                    continue
                self._emit_camera_changes(self.sample_cameras())
                now = time.monotonic()
                if now >= self._diagnostics_due:
                    self._diagnostics_due = now + self.diagnostics_interval
                    self._emit_video()
                if now >= self._learning_due:
                    self._learning_due = now + self.learning_interval
                    learning = self.sample_learning(self.get_learning())
                    if learning:
                        self._emit_learning_changes(learning)
                        if now >= self._hardware_due:
                            self._hardware_due = now + self.hardware_interval
                            self._emit_hardware(learning)
            except Exception:
                logger.exception("Realtime monitor iteration failed")

    #  event hook used by EventManager 
    def on_log(self, camera_id, video_seconds, event_name, track_ids, details, timestamp):
        data = {"event_type": event_name, "timestamp": timestamp, "video_time": round(float(video_seconds), 2),
                "track_ids": str(track_ids) if track_ids != "" else "", "details": details}
        self.hub.publish("detection_event", data, camera_id=camera_id)
        if event_name == PHONE_VIOLATION:
            self.hub.publish("phone_detection", dict(data, kind="violation"), camera_id=camera_id)

import argparse
import json
import shutil
import sqlite3
import statistics
import subprocess
import time
import urllib.request


def get(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def cpu_times():
    with open("/proc/stat") as f:
        v = list(map(int, f.readline().split()[1:]))
    return sum(v), v[3] + v[4]          # total, idle+iowait


def mem_used_mb():
    info = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    return (info["MemTotal"] - info["MemAvailable"]) / 1024


def gpu():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3).stdout
        util, used, total = [float(x) for x in out.splitlines()[0].split(",")]
        return util, used, total
    except Exception:
        return None


def slope(xs, ys):
    """Least-squares slope (units of y per second)."""
    if len(xs) < 3:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0


def image_count(path):
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as c:
            return c.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="http://127.0.0.1:9000")
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--interval", type=float, default=2)
    p.add_argument("--label", default="run")
    p.add_argument("--cameras", nargs="*", help="camera ids (default camera_01..camera_09 that answer)")
    p.add_argument("--learning-db", help="path to learning.sqlite3 to check collection keeps working")
    a = p.parse_args()

    ids = a.cameras or [f"camera_{i:02d}" for i in range(1, 10)]
    live = []
    for cid in ids:
        try:
            get(f"{a.backend}/detection/{cid}/diagnostics")
            live.append(cid)
        except Exception:
            pass
    if not live:
        raise SystemExit("No running camera answered. Start monitoring in the dashboard first.")
    print(f"Testing {len(live)} running camera(s): {', '.join(live)} for {a.minutes} min")

    series = {cid: [] for cid in live}
    cpu, ram, gpus, health = [], [], [], []
    before = image_count(a.learning_db) if a.learning_db else None
    t0 = time.time()
    prev = cpu_times()
    first = {}
    while time.time() - t0 < a.minutes * 60:
        time.sleep(a.interval)
        now = time.time() - t0
        for cid in live:
            try:
                d = get(f"{a.backend}/detection/{cid}/diagnostics")
                first.setdefault(cid, d)
                series[cid].append((now, d))
            except Exception:
                series[cid].append((now, None))
        cur = cpu_times()
        dt, di = cur[0] - prev[0], cur[1] - prev[1]
        prev = cur
        cpu.append(100.0 * (1 - di / dt) if dt else 0.0)
        ram.append(mem_used_mb())
        g = gpu()
        if g:
            gpus.append(g)
        try:
            s = time.perf_counter(); get(f"{a.backend}/health"); health.append((time.perf_counter() - s) * 1000)
        except Exception:
            health.append(None)

    report = {"label": a.label, "cameras": len(live), "minutes": a.minutes, "per_camera": {}, "system": {}}
    verdict = []
    for cid, rows in series.items():
        ok = [(t, d) for t, d in rows if d]
        if not ok:
            continue
        ages = [(t, d["frame_age_ms"]) for t, d in ok if d.get("frame_age_ms") is not None]
        lags = [d["stream_lag_s"] for _, d in ok if d.get("stream_lag_s") is not None]
        loop = [d["loop_lag_ms"] for _, d in ok if d.get("loop_lag_ms") is not None]
        last, start = ok[-1][1], first[cid]
        capfps = [d["capture_fps"] for _, d in ok if d.get("capture_fps")]
        procfps = [d["processing_fps"] for _, d in ok if d.get("processing_fps")]
        row = {
            "frame_age_ms_p50": statistics.median(a_ for _, a_ in ages) if ages else None,
            "frame_age_ms_max": max((a_ for _, a_ in ages), default=None),
            "frame_age_trend_ms_per_min": round(slope([t for t, _ in ages], [a_ for _, a_ in ages]) * 60, 1) if ages else None,
            "detections_age_ms_p50": statistics.median([d["detections_age_ms"] for _, d in ok if d.get("detections_age_ms") is not None] or [0]),
            "stream_lag_s_max": max(lags, default=None),
            "inference_ms_p50": statistics.median([d["inference_ms"] for _, d in ok]),
            "encode_ms_p50": statistics.median([d["encode_ms"] for _, d in ok]),
            "capture_fps_p50": statistics.median(capfps) if capfps else None,
            "processing_fps_p50": statistics.median(procfps) if procfps else None,
            "resyncs_during_test": last["resyncs"] - start["resyncs"],
            "reader_skipped": last["reader_skipped"], "worker_dropped": last["worker_dropped"],
            "loop_lag_ms_p95": sorted(loop)[int(len(loop) * .95)] if loop else None,
            "loop_lag_ms_max": max(loop, default=None),
            "samples_missed": sum(1 for _, d in rows if d is None),
        }
        report["per_camera"][cid] = row
        # ---- per-camera diagnosis
        notes = []
        if row["resyncs_during_test"] > 0:
            notes.append(f"stream re-opened {row['resyncs_during_test']}x because it fell behind the camera")
        if (row["frame_age_trend_ms_per_min"] or 0) > 200:
            notes.append("frame age is growing: a backlog is building")
        cap = row["capture_fps_p50"] or 0
        if cap and cap < 0.8 * max(first[cid].get("capture_fps") or cap, 20):
            notes.append(f"reader delivers only {cap:.0f} fps: decode-bound or bandwidth-bound (try a lower-resolution sub-stream)")
        if row["processing_fps_p50"] and cap and row["processing_fps_p50"] < 0.5 * cap:
            notes.append(f"detection runs at {row['processing_fps_p50']:.1f} of {cap:.0f} fps: inference-bound (picture is still fresh; boxes lag)")
        if row["stream_lag_s_max"] and row["stream_lag_s_max"] > 3:
            notes.append(f"stream lag reached {row['stream_lag_s_max']} s")
        row["notes"] = notes
        verdict.append((cid, notes))

    report["system"] = {
        "cpu_percent_avg": round(statistics.mean(cpu), 1), "cpu_percent_max": round(max(cpu), 1),
        "ram_used_mb_max": round(max(ram)), "ram_growth_mb": round(ram[-1] - ram[0]),
        "gpu_util_avg": round(statistics.mean(g[0] for g in gpus), 1) if gpus else None,
        "gpu_mem_used_mb_max": round(max(g[1] for g in gpus)) if gpus else None,
        "health_ms_p95": sorted(h for h in health if h is not None)[int(len([h for h in health if h is not None]) * .95)] if any(health) else None,
        "health_failures": sum(1 for h in health if h is None),
    }
    if a.learning_db:
        after = image_count(a.learning_db)
        report["system"]["learning_images_before"], report["system"]["learning_images_after"] = before, after
    with open(f"{a.label}.json", "w") as f:
        json.dump(report, f, indent=1)

    print(json.dumps(report["system"], indent=1))
    for cid, row in report["per_camera"].items():
        print(f"{cid}: age p50 {row['frame_age_ms_p50']} ms (trend {row['frame_age_trend_ms_per_min']} ms/min), lag max {row['stream_lag_s_max']} s, "
              f"infer {row['inference_ms_p50']} ms, encode {row['encode_ms_p50']} ms, fps cap/proc {row['capture_fps_p50']}/{row['processing_fps_p50']}, "
              f"resyncs {row['resyncs_during_test']}, loop lag p95/max {row['loop_lag_ms_p95']}/{row['loop_lag_ms_max']} ms")
        for n in row["notes"]:
            print("   !", n)
    print(f"Saved {a.label}.json")


if __name__ == "__main__":
    main()

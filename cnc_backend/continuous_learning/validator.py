# Prevent a newly model from being deployed just because training completed successfully
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path
import yaml
from .db import row_dict

MIN_SUBSET_IMAGES = 3


def _metric_block(metrics_obj):
    return {
        "precision": float(metrics_obj.mp),
        "recall": float(metrics_obj.mr),
        "map50": float(metrics_obj.map50),
        "map50_95": float(metrics_obj.map),
    }


def _fp_fn(results, class_id, block):
    counts = getattr(results, "nt_per_class", None)
    try:
        ground_truth = int(counts[class_id]) if counts is not None and len(counts) > class_id else None
    except (TypeError, ValueError, IndexError):
        ground_truth = None
    if ground_truth is None:
        return None
    precision, recall = float(block["precision"]), float(block["recall"])
    tp = round(recall * ground_truth)
    fn = ground_truth - tp
    fp = round(tp * (1 - precision) / precision) if precision > 0 else (None if tp == 0 else 0)
    return {"ground_truth": ground_truth, "true_positives": tp, "false_positives": fp, "false_negatives": fn}


def evaluate(model_path, data_yaml, split, task, class_id, device, imgsz, batch=4, half=False):
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    with tempfile.TemporaryDirectory() as tmp:
        results = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device,
                            half=half, plots=False, save_json=False, verbose=False,
                            project=tmp, name="val", exist_ok=True, workers=0)
    report = {"box": _metric_block(results.box)}
    if task == "pose":
        report["pose"] = _metric_block(results.pose)
    report["primary"] = report["pose" if task == "pose" else "box"]
    # Detection-level errors (for pose: people found / missed by the box head).
    report["errors"] = _fp_fn(results, class_id, report["box"])
    return report


def measure_speed(model_path, images, device, imgsz, half=False, runs=20):
    from ultralytics import YOLO
    import torch
    model = YOLO(str(model_path))
    images = [str(p) for p in images][:runs] or None
    if not images:
        return {"latency_ms": None, "gpu_memory_mb": None}
    on_gpu = device != "cpu" and torch.cuda.is_available()
    model.predict(images[0], imgsz=imgsz, device=device, half=half, verbose=False)  # warm-up
    if on_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for image in images:
        model.predict(image, imgsz=imgsz, device=device, half=half, verbose=False)
    if on_gpu:
        torch.cuda.synchronize()
    latency = (time.perf_counter() - start) * 1000 / len(images)
    memory = torch.cuda.max_memory_allocated() / 1024 ** 2 if on_gpu else None
    del model
    if on_gpu:
        torch.cuda.empty_cache()
    return {"latency_ms": round(latency, 2), "gpu_memory_mb": round(memory, 1) if memory else None}

# Class combines the evaluation and speed-measurement func and compares candidate and production models
class Validator:
    def __init__(self, db, cfg, evaluate_fn=evaluate, speed_fn=measure_speed):
        self.db = db
        self.cfg = cfg
        self.evaluate_fn = evaluate_fn
        self.speed_fn = speed_fn

    def _subsets(self, dataset, split):
        root = Path(dataset["path"])
        with self.db.connect() as conn:
            rows = [row_dict(r) for r in conn.execute(
                """SELECT d.file_name, d.source, i.camera_id, i.lighting
                   FROM dataset_items d LEFT JOIN images i ON i.id = d.image_id
                   WHERE d.dataset_version_id = ? AND d.split = ?""", (dataset["id"], split))]
        groups = defaultdict(list)
        for r in rows:
            path = root / "images" / split / r["file_name"]
            if r["source"] == "base":
                groups["original_data"].append(path)
            else:
                groups[f"camera:{r['camera_id']}"].append(path)
                groups[f"lighting:{r['lighting'] or 'unknown'}"].append(path)
        return {k: v for k, v in groups.items() if len(v) >= MIN_SUBSET_IMAGES}

    def compare(self, task, candidate_path, production_path, dataset, device, imgsz, batch=4, half=False,
                out_dir=None):
        cfg = self.cfg
        stats = dataset.get("stats") or {}
        if isinstance(stats, str):
            stats = json.loads(stats)
        split = "val" if stats.get("test_split_is_val") else "test"
        data_yaml = Path(dataset["path"]) / "data.yaml"
        class_id = int(cfg.phone_class_id) if task == "phone" else 0
        report = {"task": task, "dataset_version": dataset["version"], "split": split,
                  "candidate": {}, "production": {}, "subsets": {}, "checks": [], "passed": False}
        for role, path in (("candidate", candidate_path), ("production", production_path)):
            report[role] = self.evaluate_fn(path, data_yaml, split, task, class_id, device, imgsz, batch, half)

        images = sorted((Path(dataset["path"]) / "images" / split).glob("*"))
        for role, path in (("candidate", candidate_path), ("production", production_path)):
            report[role]["speed"] = self.speed_fn(path, images, device, imgsz, half)

        # Subsets: evaluate both models on each camera / lighting / original-data group.
        with tempfile.TemporaryDirectory() as tmp:
            base_data = yaml.safe_load(data_yaml.read_text())
            for name, paths in self._subsets(dataset, split).items():
                list_file = Path(tmp) / f"{name.replace(':', '_')}.txt"
                list_file.write_text("\n".join(str(p) for p in paths))
                sub_yaml = Path(tmp) / f"{name.replace(':', '_')}.yaml"
                sub = dict(base_data, val=str(list_file), test=str(list_file))
                sub_yaml.write_text(yaml.safe_dump(sub))
                entry = {"images": len(paths)}
                for role, path in (("candidate", candidate_path), ("production", production_path)):
                    entry[role] = self.evaluate_fn(path, sub_yaml, "val", task, class_id, device, imgsz,
                                                   batch, half)["primary"]
                report["subsets"][name] = entry

        report["checks"] = self.acceptance(report)
        report["passed"] = all(c["passed"] for c in report["checks"])
        if out_dir:
            out = Path(out_dir) / "validation_report.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2, default=str))
            report["report_path"] = str(out)
        return report

    def acceptance(self, report):
        cfg = self.cfg
        cand, prod = report["candidate"]["primary"], report["production"]["primary"]
        checks = []
        gain = cand["map50_95"] - prod["map50_95"]
        checks.append({
            "name": "mAP50-95 improvement",
            "passed": gain >= cfg.validation_min_map50_95_gain,
            "detail": f"{prod['map50_95']:.3f} -> {cand['map50_95']:.3f} (required gain >= "
                      f"{cfg.validation_min_map50_95_gain:+.3f})",
        })
        for metric in ("precision", "recall", "map50"):
            drop = prod[metric] - cand[metric]
            checks.append({
                "name": f"No {metric} regression",
                "passed": drop <= cfg.validation_max_metric_drop,
                "detail": f"{prod[metric]:.3f} -> {cand[metric]:.3f} (max drop {cfg.validation_max_metric_drop:.3f})",
            })
        for name, entry in report["subsets"].items():
            drop = entry["production"]["map50_95"] - entry["candidate"]["map50_95"]
            checks.append({
                "name": f"No regression on {name}",
                "passed": drop <= cfg.validation_max_camera_drop,
                "detail": f"{entry['production']['map50_95']:.3f} -> {entry['candidate']['map50_95']:.3f} "
                          f"on {entry['images']} images (max drop {cfg.validation_max_camera_drop:.3f})",
            })
        c_lat = report["candidate"].get("speed", {}).get("latency_ms")
        p_lat = report["production"].get("speed", {}).get("latency_ms")
        if c_lat and p_lat:
            increase = (c_lat - p_lat) / p_lat
            checks.append({
                "name": "Inference latency",
                "passed": increase <= cfg.validation_max_latency_increase,
                "detail": f"{p_lat:.1f} ms -> {c_lat:.1f} ms ({increase:+.0%}, max "
                          f"+{cfg.validation_max_latency_increase:.0%})",
            })
        return checks

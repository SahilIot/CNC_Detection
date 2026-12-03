# Actual YOLO training engine
import argparse
import os
import signal
import sys
import traceback
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def is_oom(exc):
    text = str(exc).lower()
    return "out of memory" in text or exc.__class__.__name__ == "OutOfMemoryError"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--root", default=None, help="isolated storage root (dry runs)")
    args = parser.parse_args(argv)

    import config
    from continuous_learning.services import build_services
    services = build_services(config, root=args.root, start_threads=False)
    run_job(services, args.job_id)


def run_job(services, job_id):
    import torch
    from ultralytics import YOLO

    from continuous_learning import hardware
    from continuous_learning.db import utc_now

    cfg = services.cfg
    trainer = services.trainer
    job = trainer.get(job_id)
    job_cfg = job["config"]
    run_dir = Path(job["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = run_dir / "STOP"

    def update(**fields):
        trainer.update_job(job_id, **fields)

    def handle_term(_signum, _frame):
        stop_flag.touch()
    signal.signal(signal.SIGTERM, handle_term)

    try:
        dataset = services.datasets.get(job["dataset_version_id"])
        device, note = hardware.resolve_device(job_cfg.get("device", "auto"))
        if note:
            print(note, flush=True)
        on_gpu = device != "cpu"
        if on_gpu:
            fraction = float(job_cfg.get("gpu_memory_fraction", cfg.training_gpu_memory_fraction))
            if 0 < fraction < 1:
                torch.cuda.set_per_process_memory_fraction(fraction, device)
        batch = job_cfg["batch"]
        if str(batch) == "auto":
            free = hardware.gpu_memory(device)[0] if on_gpu else None
            if on_gpu and free is not None:
                free = int(free * float(job_cfg.get("gpu_memory_fraction", cfg.training_gpu_memory_fraction)))
            batch = hardware.auto_batch_size(free, job_cfg["imgsz"], "pose" if job["task"] == "pose" else "detect",
                                             hardware.model_scale_from_path(job["base_model_path"]))
            if not on_gpu:
                batch = min(batch, 4)
        workers = hardware.auto_workers(job_cfg.get("workers", "auto"))
        amp = bool(job_cfg.get("half", True)) and on_gpu
        progress = {"epoch": 0, "epochs": job_cfg["epochs"], "batch": batch, "device": str(device),
                    "amp": amp, "workers": workers}
        update(status="running", started_at=job.get("started_at") or utc_now(), pid=os.getpid(),
               progress=progress)

        def on_epoch_end(yolo_trainer):
            metrics = {k: float(v) for k, v in (yolo_trainer.metrics or {}).items()
                       if isinstance(v, (int, float))}
            loss = getattr(yolo_trainer, "tloss", None)
            if loss is not None:
                try:
                    metrics["train_loss"] = float(loss.sum())
                except Exception:
                    pass
            # Ultralytics fires this once more for the final best.pt check.
            epoch = min(int(yolo_trainer.epoch) + 1, int(yolo_trainer.epochs))
            mem = torch.cuda.max_memory_reserved() / 1024 ** 2 if on_gpu else None
            progress.update(epoch=epoch, epochs=int(yolo_trainer.epochs), metrics=metrics,
                            gpu_memory_mb=round(mem, 1) if mem else None)
            trainer.add_metrics(job_id, epoch, metrics)
            update(progress=progress)
            if stop_flag.exists():
                yolo_trainer.stop = True  # Ultralytics finishes the epoch and saves last.pt

        last = run_dir / "train" / "weights" / "last.pt"
        resume = bool(job.get("resume_count")) and last.is_file()
        attempt_batch = batch
        model = None
        while True:
            try:
                if resume:
                    model = YOLO(str(last))
                    model.add_callback("on_fit_epoch_end", on_epoch_end)
                    model.train(resume=True)
                else:
                    model = YOLO(job["base_model_path"])
                    model.add_callback("on_fit_epoch_end", on_epoch_end)
                    model.train(
                        data=str(Path(dataset["path"]) / "data.yaml"), epochs=job_cfg["epochs"],
                        imgsz=job_cfg["imgsz"], batch=attempt_batch, workers=workers, device=device,
                        amp=amp, patience=job_cfg.get("patience", cfg.training_patience),
                        project=str(run_dir), name="train", exist_ok=True, plots=False, verbose=False,
                        seed=0, deterministic=False, cache=False,
                    )
                break
            except Exception as exc:
                if on_gpu and is_oom(exc) and attempt_batch > 1 and not resume:
                    attempt_batch = max(1, attempt_batch // 2)
                    print(f"CUDA out of memory; retrying with batch={attempt_batch}", flush=True)
                    progress.update(batch=attempt_batch, oom_retries=progress.get("oom_retries", 0) + 1)
                    update(progress=progress)
                    model = None
                    torch.cuda.empty_cache()
                    continue
                raise

        if stop_flag.exists():
            update(status="stopped", finished_at=utc_now(),
                   error="Stopped by administrator; no candidate was registered")
            return

        best = run_dir / "train" / "weights" / "best.pt"
        if not best.is_file():
            raise RuntimeError("Training finished without producing best.pt")
        train_config = dict(job_cfg, batch=attempt_batch, device=str(device), amp=amp, workers=workers,
                            dataset_version=dataset["version"], base_model=job["base_model_path"])
        candidate = services.registry.register_candidate(
            job["task"], best, training_job_id=job_id, dataset_version_id=dataset["id"],
            train_config=train_config, notes=f"Training job {job_id}")
        update(candidate_version_id=candidate["id"], progress=dict(progress, stage="validating"))

        production = services.registry.production(job["task"])
        production_path = production["path"] if production else job["base_model_path"]
        if on_gpu:
            torch.cuda.empty_cache()
        report = services.validator.compare(
            job["task"], candidate["path"], production_path, dataset, device, job_cfg["imgsz"],
            batch=max(1, min(attempt_batch, 8)), half=amp, out_dir=run_dir)
        services.registry.set_validation(candidate["id"], report, report["passed"], report.get("report_path"))
        update(status="completed", finished_at=utc_now(), progress=dict(progress, stage="done"))
    except Exception as exc:
        traceback.print_exc()
        message = str(exc)
        if is_oom(exc):
            message = ("GPU ran out of memory even at batch size 1. Reduce TRAINING_IMAGE_SIZE, close other "
                       "GPU programs, or train on CPU. Live monitoring was not affected. " + message)
        update(status="failed", finished_at=utc_now(), error=message[:2000])
        sys.exit(1)


if __name__ == "__main__":
    main()

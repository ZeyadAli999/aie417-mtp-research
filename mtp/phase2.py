"""Run the Kaggle readiness check or a shard of the frozen Phase 2 plan."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import torch

from .benchmark import TRAIN_ARRAY_SHA256
from .data import PackedSplit, prepare
from .model import ADAPTIVE_VARIANTS, VARIANTS
from .recovery import atomic_json, provenance
from .train import read_events


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIGESTS = {
    "train": TRAIN_ARRAY_SHA256,
    "validation": "8b2dea6a9bfe160697d481887e06abdbe148121b4e7634b760adc8aa2975f900",
}
TRAINING_FLAGS = ["--device", "cuda", "--precision", "fp16", "--batch-size", "32",
                  "--lr", "0.0001", "--weight-decay", "0.01", "--lambda-aux", "0.5",
                  "--checkpoint-every", "1000", "--keep", "2", "--initial-validation"]


def verify_runtime(source_commit):
    if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Phase 2 execution requires Kaggle")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("CUDA device 0 must be a Tesla T4")
    runtime = provenance(torch.device("cuda:0"))
    if runtime["source_commit"] != source_commit or runtime["tracked_tree_dirty"]:
        raise RuntimeError("Use the clean, agreed source commit")
    runtime["nvidia_driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    runtime["visible_gpus"] = torch.cuda.device_count()
    runtime["compute_capability"] = list(torch.cuda.get_device_capability(0))
    return runtime


def prepare_inputs(data):
    frozen = json.loads((ROOT / "results/phase1/config.json").read_text())
    pins = frozen["data"]
    prepare(data, pins["sequence_length"], pins["model_revision"], pins["dataset_revision"],
            splits=tuple(SPLIT_DIGESTS))
    for name, expected in SPLIT_DIGESTS.items():
        dataset = PackedSplit(data, name)
        digest = hashlib.sha256(dataset.ids.astype("<i4", copy=False).tobytes())
        digest.update(dataset.lengths.astype("<i4", copy=False).tobytes())
        if digest.hexdigest() != expected:
            raise ValueError(f"Prepared {name} array content differs from Phase 1")
    return frozen["initial_backbone_sha256"]


def train(data, output, seed, variant, epochs, timeout, *, resume=None, stop_after=None):
    args = [sys.executable, "-u", "-m", "mtp.train", "--data", str(data), "--output", str(output),
            "--seed", str(seed), "--variant", variant, "--epochs", str(epochs), *TRAINING_FLAGS]
    if resume:
        args.extend(["--resume", str(resume)])
    if stop_after:
        args.extend(["--stop-after", str(stop_after)])
    subprocess.run(args, cwd=ROOT, timeout=timeout, check=True)


def pilot(data, scratch, save, report, backbone):
    for variant in VARIANTS:
        output = scratch / variant
        steps = 192 if variant == "ga_mtp" else 128
        start = time.perf_counter()
        train(data, output, 417, variant, 1, 600, stop_after=steps)
        if variant == "ga_mtp":
            latest = sorted((output / "recovery").glob("update-*.pt"))[-1]
            train(data, output, 417, variant, 1, 600, resume=latest)
        events = read_events(output / "events.jsonl")
        identity = next(e for e in events if e["event"] == "initial_checkpoint_identity")
        if identity["initial_backbone_sha256"] != backbone:
            raise ValueError("Pilot backbone differs from the Phase 1 starting weights")
        updates = [e for e in events if e["event"] == "update"]
        expected = 595 if variant == "ga_mtp" else steps
        if [e["update"] for e in updates] != list(range(1, expected + 1)) or any(
            e["fp16_loss_scale"] != 128 or e["sampled_weight_max_change"] <= 0 for e in updates
        ):
            raise ValueError(f"{variant} failed the loss scale or optimizer update check")
        row = {
            "variant": variant, "updates": expected, "elapsed_seconds": time.perf_counter() - start,
            "loss_range": [min(e["loss"] for e in updates), max(e["loss"] for e in updates)],
            "max_gradient_norm": max(e["grad_norm_before_clip"] for e in updates),
            "zero_weight_reasons": dict(Counter(e["zero_weight_reason"] for e in updates
                                                if e.get("zero_weight_reason"))),
            "undefined_cosines": sum(e["gradient_cosine"] is None for e in updates) if variant in ADAPTIVE_VARIANTS else None,
        }
        if variant == "ga_mtp":
            metrics = json.loads((output / "metrics.json").read_text())
            if len(metrics["epochs"]) != 1 or len(metrics["resume_segments"]) != 1:
                raise ValueError("GA-MTP did not reach terminal validation after recovery")
            row["epoch_metrics"] = metrics["epochs"][0]
            row["checkpoint_seconds"] = metrics["recovery_checkpoint_seconds"] + metrics["final_checkpoint_seconds"]
        report["runs"].append(row)
        save()


def official(data, output, jobs, previous, save, report, backbone):
    plan = json.loads((ROOT / "experiments/phase2.json").read_text())
    runtime = report["software"]
    if any(runtime[k] != value for k, value in plan["software"].items()):
        raise ValueError("Kaggle software differs from the frozen plan")
    epochs = plan["epochs"]
    deadline = time.monotonic() + 10 * 3600
    for seed, variant in jobs:
        directory = output / f"seed-{seed}" / variant
        prior = previous / directory.relative_to(output) if previous else None
        if not directory.exists() and prior and prior.is_dir():
            shutil.copytree(prior, directory)
        metrics_path = directory / "metrics.json"
        row = {"seed": seed, "variant": variant, "status": "running"}
        report["runs"].append(row)
        save()
        try:
            if not metrics_path.is_file():
                checkpoints = sorted((directory / "recovery").glob("update-*.pt"))
                if not checkpoints and directory.exists() and any(directory.iterdir()):
                    # Preserve startup diagnostics and leave a clean directory for the retry.
                    directory.rename(directory.with_name(f"{directory.name}-startup-{time.time_ns()}"))
                train(data, directory, seed, variant, epochs, max(1, deadline - time.monotonic()),
                      resume=checkpoints[-1] if checkpoints else None)
            result = json.loads(metrics_path.read_text())
            if (result["provenance"]["source_commit"] != runtime["source_commit"]
                    or result["config"]["variant"] != variant or result["config"]["seed"] != seed
                    or result["initial_backbone_sha256"] != backbone
                    or len(result["epochs"]) != epochs or not (directory / "checkpoint.pt").is_file()
                    or result["optimizer_updates"] != epochs * plan["updates_per_epoch"]
                    or result["tokens_processed"] != epochs * plan["nonpadding_tokens_per_epoch"]
                    or result["validation"]["valid_targets"] != plan["validation_targets"]):
                raise ValueError("Terminal artifacts differ from the frozen run")
            ppl = result["validation"]["perplexity"]
            if not math.isfinite(ppl):
                raise FloatingPointError("Nonfinite terminal validation perplexity")
            row.update(status="complete", epochs=epochs, validation_perplexity=ppl,
                       updates=result["optimizer_updates"], training_seconds=result["training_seconds"])
        except (OSError, ValueError, FloatingPointError, subprocess.SubprocessError) as error:
            # A normal notebook exit lets Kaggle persist the last recovery and all completed runs.
            row.update(status="interrupted", detail=str(error))
            save()
            return False
        save()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, help="Mounted output from the previous version")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--jobs", nargs="+", metavar="SEED:VARIANT")
    args = parser.parse_args()
    jobs = []
    for job in args.jobs or []:
        seed, separator, variant = job.partition(":")
        if not separator or seed not in {"417", "418", "419"} or variant not in VARIANTS:
            parser.error(f"Invalid Phase 2 job {job!r}")
        jobs.append((int(seed), variant))
    if len(set(jobs)) != len(jobs):
        parser.error("Duplicate jobs")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "mode": "pilot" if args.pilot else "official", "runs": []}

    def save():
        atomic_json(args.output / "status.json", report)

    try:
        report["software"] = verify_runtime(args.source_commit)
        with tempfile.TemporaryDirectory(prefix="phase2-") as temp:
            scratch = Path(temp)
            data = scratch / "data"
            backbone = prepare_inputs(data)
            if args.pilot:
                pilot(data, scratch, save, report, backbone)
                done = True
            else:
                done = official(data, args.output, jobs, args.resume_from, save, report, backbone)
            report["status"] = "complete" if done else "interrupted"
    except Exception as error:
        report.update(status="blocked", detail=f"{type(error).__name__}: {error}")
        print(report["detail"], flush=True)
    finally:
        save()


if __name__ == "__main__":
    main()

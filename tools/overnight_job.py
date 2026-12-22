"""Cloud-only entry point for the two standalone P2-010 batch jobs."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen

import torch

from mtp.cache_study import run as benchmark
from mtp.data import MODEL_ID, MODEL_REVISION
from mtp.long_horizon import exact_inputs
from mtp.model import Predictor
from mtp.pilot import BACKBONE_SHA, read_json, require, training_config
from mtp.recovery import atomic_json, backbone_digest, sha256_file
from pilot_job import runtime


def utc():
    return datetime.now(timezone.utc).isoformat()


def verified_model(source, plan):
    model_dir = source / "inference_weights"
    model_dir.mkdir()
    for name, pins in plan["benchmark"]["public_weights"].items():
        path = model_dir / name
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}"
        with urlopen(url, timeout=45) as response, path.open("xb") as file:
            shutil.copyfileobj(response, file)
        require(path.stat().st_size == pins["bytes"] and sha256_file(path) == pins["sha256"],
                f"Public model source differs for {name}")
    predictor = Predictor.from_pretrained(str(model_dir), MODEL_REVISION, "ntp")
    require(backbone_digest(predictor) == BACKBONE_SHA, "Benchmark model backbone differs")
    model = predictor.lm.to(device="cuda:0", dtype=torch.float16).eval()
    require(model.config._attn_implementation == "sdpa" and model.config.max_position_embeddings >= 768,
            "Benchmark backend or context differs")
    return model


def training(source, out, plan, status, deadline, save):
    recipe = plan["training"]
    require(shutil.disk_usage(out).free >= 15 * 2**30, "Insufficient free training storage")
    prefix, _ = training_config(source / "pilot_preregistration.json")
    data, stats = exact_inputs(Path("/kaggle/input"), plan["input_manifest_sha256"], prefix)
    require(stats["splits"]["validation"]["head1_targets"] == 245511, "Validation denominator differs")
    require(deadline - time.monotonic() >= recipe["required_time_before_start_seconds"],
            "Insufficient time to start the full matched cohort")
    summaries = {}
    for arm, limit in recipe["arm_budgets_seconds"].items():
        stage = {"arm": arm, "status": "running", "started_utc": utc()}
        status["stages"].append(stage)
        save()
        arm_dir = out / arm
        cutoff = min(deadline, time.monotonic() + limit)
        try:
            require(cutoff - time.monotonic() >= recipe["arm_start_floors_seconds"][arm],
                    "Insufficient time to start this complete arm")
            require(shutil.disk_usage(out).free >= 4 * 2**30, "Insufficient checkpoint space")
            cmd = [sys.executable, "-B", "-u", "-m", "mtp.overnight_training", str(source), str(data),
                   str(arm_dir), str(out / "runtime.json"), arm, str(cutoff - 45)]
            with (out / f"{arm}.log").open("x", encoding="utf-8") as log:
                subprocess.run(cmd, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True,
                               timeout=cutoff - time.monotonic())
            receipt = read_json(arm_dir / "receipt.json")
            require(receipt["status"] == "complete" and receipt["terminal"]["epoch"] == recipe["epochs"]
                    and receipt["terminal"]["updates"] == recipe["updates_per_arm"], "Arm terminal result differs")
            summaries[arm] = receipt
            stage.update(status="complete", terminal_sha256=receipt["terminal_sha256"])
        except Exception as exc:
            stage.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            stage["finished_utc"] = utc()
            save()
    comparisons = []
    for arm, historical in plan["historical_epoch_8"].items():
        if arm in summaries:
            current = summaries[arm]["terminal"]["validation"]
            comparisons.append({"arm": arm, "p2_007d_epoch_8": historical, "p2_010_epoch_8": current,
                                "new_minus_historical": {k: current[k] - historical[k]
                                                         for k in ("cross_entropy", "perplexity", "top1_accuracy")}})
    atomic_json(out / "cohort.json", {
        "status": "complete" if len(summaries) == len(recipe["arms"]) else "incomplete",
        "arm_receipts": summaries, "epoch_8_descriptive_comparisons": comparisons,
        "historical_base_ntp": "No matched seed-502 NTP run in P2-007D.",
        "comparability": "Pinned opening, input digests, update order, validation denominator and optimizer semantics. "
                         "Constant 0.0001 historical checkpoints and lower initial LR with decay are a joint recipe contrast.",
        "interpretation": plan["interpretation"],
    })
    return len(summaries) == len(recipe["arms"])


def run(args):
    source, out = args.source, args.out
    plan = read_json(source / "registration.json")
    status = {"task": "P2-010", "job": args.job, "status": "running", "started_utc": utc(), "stages": []}

    def save():
        atomic_json(out / "job_status.json", status)
        print(status, flush=True)

    save()
    try:
        require(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), "Batch execution requires Kaggle")
        require(sha256_file(source / "registration.json") == args.registration_sha, "Registration SHA differs")
        info = runtime(read_json(source / "phase2.json")["software"], args.source_commit)
        info.update(free_output_bytes=shutil.disk_usage(out).free, registration_sha256=args.registration_sha)
        atomic_json(out / "runtime.json", info)
        if args.job == "benchmark":
            require(shutil.disk_usage(source).free >= 2 * 2**30, "Insufficient benchmark scratch space")
            stage = {"name": "kv_cache", "status": "running", "started_utc": utc()}
            status["stages"].append(stage)
            save()
            require(sha256_file(source / "prompt_ids.json") == plan["benchmark"]["prompt_token_ids_sha256"],
                    "Frozen benchmark prompt IDs differ")
            model = verified_model(source, plan)
            complete = benchmark(model, plan, read_json(source / "prompt_ids.json"), out, args.deadline)
            stage.update(status=read_json(out / "benchmark.json")["status"], finished_utc=utc())
        else:
            complete = training(source, out, plan, status, args.deadline, save)
        status["status"] = "complete" if complete else "incomplete"
    except Exception as exc:
        status.update(status="blocked", error=f"{type(exc).__name__}: {exc}")
        for stage in status["stages"]:
            if stage["status"] == "running":
                stage.update(status="failed", finished_utc=utc(), error=status["error"])
    finally:
        status["finished_utc"] = utc()
        save()
    return status["status"] == "complete"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("benchmark", "training"))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("registration_sha")
    parser.add_argument("source_commit")
    parser.add_argument("deadline", type=float)
    raise SystemExit(0 if run(parser.parse_args()) else 1)

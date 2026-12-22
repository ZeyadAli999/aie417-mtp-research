"""Autonomous serial driver for the six preregistered clipping arms."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from clip_review import check_receipt, summaries
from mtp.long_horizon import exact_inputs
from mtp.pilot import read_json, require, training_config
from mtp.recovery import atomic_json, sha256_file
from pilot_job import runtime


def utc():
    return datetime.now(timezone.utc).isoformat()


def main(source, out, registration_sha, deadline):
    state = {"task": "P2-011B", "started_utc": utc(), "status": "running", "stages": []}
    status_path = out / "job_status.json"
    atomic_json(status_path, state)
    try:
        require(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), "Cloud batch session required")
        registration = source / "registration.json"
        require(sha256_file(registration) == registration_sha, "Preregistered recipe hash differs")
        plan = read_json(registration)
        require(plan["task"] == "P2-011B" and len(plan["runs"]) == 6 and plan["training"]["epochs"] == 8,
                "Unexpected cohort scope")
        info = runtime(read_json(source / "phase2.json")["software"], plan["source_commit"])
        info.update(registration_sha256=registration_sha, free_output_bytes=shutil.disk_usage(out).free)
        atomic_json(out / "runtime.json", info)
        require(info["free_output_bytes"] >= 13 * 2**30, "Insufficient disk for both inference checkpoints plus recovery per arm")
        prefix, _ = training_config(source / "pilot_preregistration.json")
        data, stats = exact_inputs(Path("/kaggle/input"), plan["input_manifest_sha256"], prefix)
        require(stats["splits"]["validation"]["head1_targets"] == 245511, "Validation input differs")
        require(deadline - time.monotonic() >= plan["cohort_start_floor_seconds"], "Time left cannot accommodate the full cohort")
        complete = {}
        for run_id, spec in plan["runs"].items():
            stage = {"run_id": run_id, **spec, "status": "running", "started_utc": utc()}
            state["stages"].append(stage)
            atomic_json(status_path, state)
            arm_dir = out / run_id
            try:
                cutoff = min(deadline, time.monotonic() + spec["budget_seconds"])
                require(shutil.disk_usage(out).free >= 3 * 2**30, "Insufficient arm checkpoint scratch")
                require(cutoff - time.monotonic() >= spec["start_floor_seconds"], "Insufficient time to start this arm")
                cmd = [sys.executable, "-B", "-u", "-m", "mtp.clip_ablation", str(source), str(data),
                       str(arm_dir), str(out / "runtime.json"), run_id, str(cutoff - 60)]
                with (out / f"{run_id}.log").open("x", encoding="utf-8") as log:
                    subprocess.run(cmd, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True,
                                   timeout=cutoff - time.monotonic())
                row = read_json(arm_dir / "receipt.json")
                require(row["run_id"] == run_id, "Run identity differs")
                check_receipt(arm_dir, spec, row)
                complete[run_id] = row
                stage.update(status="complete", terminal_sha256=row["terminal_sha256"],
                             best_validation_sha256=row["best_validation_sha256"])
            except Exception as exc:
                stage.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                stage["finished_utc"] = utc()
                atomic_json(status_path, state)
                summaries(out, plan, complete)
                print(run_id, stage["status"], flush=True)
        state["status"] = "complete" if len(complete) == len(plan["runs"]) else "incomplete"
    except Exception as exc:
        state.update(status="blocked", error=f"{type(exc).__name__}: {exc}")
    finally:
        state["finished_utc"] = utc()
        atomic_json(status_path, state)
    return state["status"] == "complete"


if __name__ == "__main__":
    source, out, registration_sha, deadline = sys.argv[1:]
    raise SystemExit(0 if main(Path(source), Path(out), registration_sha, float(deadline)) else 1)

"""Freeze and build private, standalone P2-010 Kaggle notebooks from verified inputs."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import subprocess
import zipfile

from transformers import AutoTokenizer

from mtp.data import MODEL_ID, MODEL_REVISION
from mtp.inference_benchmark import LENGTHS, PROMPTS
from mtp.recovery import sha256_file


ROOT = Path(__file__).resolve().parents[1]
LANES = {
    "benchmark": ("evidence-lane-b", "AIE417 P2-010 KV Cache", 7200),
    "training": ("evidence-lane-a", "AIE417 P2-010 Exploratory Cohort", 14400),
}
PRIMARY = {
    "science": (
        "The observatory recorded each star through several filters on cold nights. Before comparing the images, "
        "the team aligned the fields, estimated background light, and checked the sensor against reference stars. "
        "They repeated these measurements at intervals to track changes in atmospheric conditions. "
    ),
    "narrative": (
        "Morning light reached the harbor as the old ferry came into view. The baker counted the baskets of bread "
        "on the pier while the captain adjusted the ropes. A messenger carrying a folded map waited near the gate "
        "and watched the gulls sweep over the empty boats. "
    ),
}


def dump(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def save(path, value):
    with path.open("xb") as stream:
        stream.write(dump(value))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(evidence, local_inputs, history):
    prior = json.loads((evidence / "new_cohort_plan.json").read_bytes())
    pins = json.loads((local_inputs / "input_manifest.json").read_bytes())
    assert sha256_file(local_inputs / "input_manifest.json") == prior["input_manifest_sha256"]
    for name, expected in pins["files"].items():
        path = local_inputs / name
        assert path.stat().st_size == expected["bytes"] and sha256_file(path) == expected["sha256"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    texts = {**{name: text * 18 for name, text in PRIMARY.items()}, **PROMPTS}
    ids = {name: tokenizer.encode(text, add_special_tokens=False) for name, text in texts.items()}
    ids.update({name: ids[name][:512] for name in PRIMARY})
    cases = [{"family": "primary", "prompt": p, "prompt_tokens": n, "new_tokens": g}
             for n, g, p in product((32, 128, 256, 512), (32, 64, 128, 256), PRIMARY)]
    cases += [{"family": "historical_workload", "prompt": p, "prompt_tokens": len(ids[p]), "new_tokens": g}
              for p, g in product(PROMPTS, LENGTHS)]
    assert [len(ids[n]) for n in PROMPTS] == [6, 14, 49] and all(len(ids[n]) == 512 for n in PRIMARY)
    historical = json.loads(history.read_bytes())
    assert [(c["prompt"], c["prompt_tokens"], c["new_tokens"]) for c in historical["cases"]] == [
        (c["prompt"], c["prompt_tokens"], c["new_tokens"]) for c in cases if c["family"] == "historical_workload"
    ]
    archived = json.loads((evidence / "execution_receipt.json").read_bytes())
    assert archived["status"] == "complete" and len(archived["runs"]) == 3
    opening = archived["runs"][0]["audit"]["opening"]
    assert all(run["audit"]["opening"] == opening and run["audit"]["passed"] for run in archived["runs"])
    order = json.loads((evidence / "seed502_preflight.json").read_bytes())["epochs"][:8]
    references = {}
    for run in archived["runs"]:
        arm = run["arm"]
        metrics = json.loads((evidence / "remote" / arm / "exploratory" / arm / "metrics.json").read_bytes())
        assert metrics["epochs"][7]["epoch"] == 8
        references[arm] = metrics["epochs"][7]["validation"]
    plan = {
        "task": "P2-010", "registered_utc": datetime.now(timezone.utc).isoformat(),
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "tokenizer_revision": MODEL_REVISION},
        "account_lanes": LANES, "aggregate_gpu_cap_seconds": 23400, "held_out_reserved_seconds": 1800,
        "allowed_splits": ["train", "validation"], "input_manifest_sha256": prior["input_manifest_sha256"],
        "training_input_dataset": prior["dataset"], "historical_opening": opening, "historical_order": order,
        "historical_epoch_8": references, "historical_source_commit": archived["source_commit"],
        "historical_p2_004_sha256": sha256_file(history),
        "interpretation": "Single development seed and exploratory joint recipe, motivated by prior observations. "
                          "No independent confirmation, individual hyperparameter attribution, or interim recipe selection.",
        "training": {
            "seed": 502, "epochs": 8, "initial_lr": 5e-5, "updates_per_arm": 4760, "hardware": "Tesla T4",
            "batch_size": 32, "sequence_length": 128, "precision": "fp16", "endpoint": "epoch_8",
            "lr_semantics": "Before update k (1-based), lr=5e-5*(4761-k)/4760. After update 4760, scheduler state is zero.",
            "optimizer": "Pinned AdamW options, objective, gradient clipping and FP16 scale from the historical cohort",
            "arms": {"base_ntp": "ntp", "standard_mtp": "mtp", "ga_mtp_v1": "ga_mtp", "calibrated_ga_mtp_v2": "ga_mtp"},
            "arm_budgets_seconds": {"base_ntp": 2450, "standard_mtp": 2950, "ga_mtp_v1": 3650, "calibrated_ga_mtp_v2": 3850},
            "arm_start_floors_seconds": {"base_ntp": 1600, "standard_mtp": 2300, "ga_mtp_v1": 2850, "calibrated_ga_mtp_v2": 2950},
            "required_time_before_start_seconds": 11000,
            "checkpoint_policy": "Atomic per-epoch recovery, retain last two per arm, plus terminal inference weights and digests.",
        },
        "benchmark": {
            "hardware": "Tesla T4", "precision": "fp16", "batch_size": 1, "attention": "sdpa",
            "decoding": "Fixed new-token count, greedy argmax, EOS does not stop",
            "boundary": "CUDA events for prefill forward, first-token readiness and subsequent decode. "
                        "Synchronized wall clock from before the request to device completion excludes tokenization and host token transfer.",
            "memory": "CUDA peak allocated, delta over resident and reserved. Allocator warmed; peak stats reset each timed request.",
            "order": "Alternate paired execution order within each case and alternate first mode between consecutive cases.",
            "warmup_pairs": 2, "timed_pairs": 6, "negligible_threshold": 1.05,
            "cases": cases, "prompt_token_ids_sha256": digest(dump(ids)),
            "public_weights": {name: pins["files"][name] for name in ("config.json", "model.safetensors")},
            "p2_004_summary": historical["summary"],
        },
    }
    assert sum(v[-1] for v in LANES.values()) + plan["held_out_reserved_seconds"] == plan["aggregate_gpu_cap_seconds"]
    return plan, ids


def build(output, pilot, job, plan, ids, commit):
    account, title, timeout = LANES[job]
    sources = {f"mtp/{p.name}": p.read_bytes() for p in sorted((ROOT / "mtp").glob("*.py"))}
    sources.update({name: (pilot / name).read_bytes() for name in ("pilot_job.py", "pilot_preregistration.json")})
    sources.update({
        "registration.json": dump(plan), "prompt_ids.json": dump(ids),
        "phase2.json": (ROOT / "experiments/phase2.json").read_bytes(),
        "overnight_job.py": (ROOT / "tools/overnight_job.py").read_bytes(),
    })
    assert digest(sources["pilot_preregistration.json"]) == "faba8b796388dcef2aeccb7352227819f5bb72990997da822183e5fcff652a30"
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for name, body in sources.items():
            package.writestr(zipfile.ZipInfo(name, (2026, 12, 19, 0, 0, 0)), body, compress_type=zipfile.ZIP_DEFLATED)
    payload = archive.getvalue()
    constants = {
        "PAYLOAD": base64.b64encode(payload).decode(), "SOURCE_SHA": digest(payload),
        "SOURCE_FILES": {name: digest(body) for name, body in sources.items()},
        "COMMIT": commit, "INPUT_SHA": plan["input_manifest_sha256"], "REG_SHA": digest(sources["registration.json"]),
        "JOB": job, "TIMEOUT": timeout,
    }
    template = (pilot / "gpu_bootstrap.py.txt").read_text(encoding="utf-8-sig")
    prefix = template[:template.index("    driver = [")].replace("/kaggle/working/pilot", "/kaggle/working")
    prefix = prefix.replace('out = Path("/kaggle/working")', 'out = Path("/kaggle/working/p2-010-" + JOB)')
    prefix = prefix.replace("/tmp/aie417-p2-007b", "/tmp/aie417-p2-010")
    prefix = prefix.replace('    root.mkdir()', '    root.mkdir()\n    if shutil.disk_usage(root).free < 10 * 2**30:\n        raise RuntimeError("Pinned software scratch is below 10 GiB")')
    tail = """    driver = [str(py), "-B", "-u", str(source / "overnight_job.py"), JOB, str(source), str(out),
              REG_SHA, COMMIT, str(started + TIMEOUT - 360)]
    with (out / "driver.log").open("x", encoding="utf-8") as log:
        run = subprocess.run(driver, env=env, cwd=source, stdout=log, stderr=subprocess.STDOUT,
                             check=False, timeout=max(1, started + TIMEOUT - 300 - time.monotonic()))
    boot.update(driver_exit_code=run.returncode, status="complete" if run.returncode == 0 else "stage_incomplete")
except Exception as exc:
    boot["error"] = f"{type(exc).__name__}: {exc}"
finally:
    boot.update(finished_utc=utc(), elapsed_seconds=time.monotonic()-started, registration_sha256=REG_SHA)
    for filename, body in (("bootstrap.json", (json.dumps(boot, indent=2) + "\\n").encode()),
                           ("registration.json", source.joinpath("registration.json").read_bytes()
                            if "source" in globals() and source.joinpath("registration.json").is_file() else b"")):
        if body:
            tmp = out / (filename + ".part")
            tmp.write_bytes(body)
            tmp.replace(out / filename)
    files = {}
    for path in sorted(out.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(out).as_posix()] = {"bytes": path.stat().st_size,
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    tmp = out / "manifest.json.part"
    tmp.write_text(json.dumps({"task": "P2-010", "stage": JOB, "registration_sha256": REG_SHA,
                               "files": files}, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(out / "manifest.json")
    print(boot, flush=True)
"""
    code = "\n".join(f"{key} = {value!r}" for key, value in constants.items()) + "\n\n" + prefix + tail
    compile(code, f"{job}.ipynb", "exec")
    folder = output / job
    folder.mkdir()
    slug = title.lower().replace(" ", "-")
    save(folder / "kernel-metadata.json", {
        "id": f"{account}/{slug}", "title": title, "code_file": "run.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [plan["training_input_dataset"]] if job == "training" else [],
        "competition_sources": [], "kernel_sources": [], "model_sources": [],
    })
    save(folder / "run.ipynb", {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"}},
        "cells": [{"id": f"p2-010-{job}", "cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": code.splitlines(keepends=True)}],
    })
    return {**{key: val for key, val in constants.items() if key != "PAYLOAD"},
            "notebook_sha256": sha256_file(folder / "run.ipynb"), "metadata_sha256": sha256_file(folder / "kernel-metadata.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "local_inputs", "history", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip(), "Use committed source"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    plan, ids = prepare(args.evidence, args.local_inputs, args.history)
    save(args.output / "registration.json", plan)
    save(args.output / "prompt_ids.json", ids)
    pilot = args.evidence.parent / "AIE417_P2-007B_Pilot_Review"
    save(args.output / "build_receipt.json", {job: build(args.output, pilot, job, plan, ids, commit) for job in LANES})


if __name__ == "__main__":
    main()

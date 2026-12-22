"""Freeze and seal the independent P2-011B Kaggle batch."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import zipfile


from mtp.data import MODEL_ID, MODEL_REVISION, PackedSplit
from mtp.pilot import IndexedSplit, digest_bytes, training_config
from mtp.train import epoch_batches

ROOT = Path(__file__).resolve().parents[1]
BASE = "c459a7472b89ba6f5210a069fea65a0f2b199c44"
REF = "evidence-lane-a/aie417-p2-011b-clipping-ablation"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dump(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def save(path, value):
    with path.open("xb") as stream:
        stream.write(dump(value))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def order(train, seed):
    running_tokens = 0
    steps = 0
    digest = "00" * 32
    out = []
    for epoch in range(8):
        for _, (indices, _, mask) in epoch_batches(IndexedSplit(train), 32, seed, epoch, 0):
            require(bool((mask[:, :-1] & mask[:, 1:]).any()), "Empty update in seed order")
            digest = digest_bytes(bytes.fromhex(digest) + indices.numpy().astype("<i8", copy=False).tobytes()
                                  + mask.numpy().tobytes())
            running_tokens += int(mask.sum())
            steps += 1
        require((steps, running_tokens) == ((epoch + 1) * 595, (epoch + 1) * 2393704), "Seed order budget differs")
        out.append({"epoch": epoch + 1, "updates": steps, "cumulative_tokens": running_tokens, "order_chain_sha256": digest})
    return out


def baseline(old, old_plan, audit, cpu, pilot):
    launch = read(old / "training_launch_receipt.json")
    manifest = old / "verified_remote/training/p2-010-training/manifest.json"
    prior = audit["provider"]["training"]
    require(launch["versioned_reference"] == prior["versioned_reference"] == "evidence-lane-a/aie417-p2-010-exploratory-cohort/1"
            and prior["job_state"] == "complete" and prior["runtime"]["source_commit"] == BASE
            and sha(manifest.read_bytes()) == prior["manifest_sha256"]
            and sha((old / "registration.json").read_bytes()) == prior["registration_sha256"], "Archived control provenance differs")
    require(prior["runtime"]["hardware"] == "Tesla T4" and prior["runtime"]["visible_gpu_count"] == 1
            and prior["runtime"]["packages"] == read(ROOT / "experiments/phase2.json")["software"]["packages"],
            "Archived runtime differs")
    pins = read(manifest)["files"]
    out = {}
    for arm, stats in audit["cohort"].items():
        rel = f"{arm}/"
        root = manifest.parent / arm
        for name in ("opening.json", "events.jsonl", "receipt.json", "epochs.json"):
            data = (root / name).read_bytes()
            require({"bytes": len(data), "sha256": sha(data)} == pins[rel + name], f"{arm} control artifact changed: {name}")
        rows = read(root / "epochs.json")
        initial = read(root / "opening.json")
        receipt = read(root / "receipt.json")
        require(receipt["terminal"] == rows[-1] and receipt["terminal_sha256"] == pins[rel + "checkpoint.pt"]["sha256"]
                and receipt["terminal"]["updates"] == 4760 and receipt["terminal"]["epoch"] == 8
                and receipt["terminal"]["validation"]["valid_targets"] == 245511
                and stats["optimizer_skips"] == 0 and stats["fp16_loss_scale"] == 128, f"{arm} control endpoint differs")
        timeline = [{"epoch": 0, "updates": 0, "validation": initial["initial_validation"]}, *rows]
        best = min(timeline, key=lambda item: item["validation"]["cross_entropy"])
        peak = max(timeline, key=lambda item: item["validation"]["top1_accuracy"])
        best = {k: best[k] for k in ("epoch", "updates", "validation")}
        peak = {k: peak[k] for k in ("epoch", "updates", "validation")}
        require(receipt["descriptive_best_epoch"] == best["epoch"]
                and receipt["descriptive_best_validation"] == best["validation"] and
                stats["peak_accuracy_epoch"] == peak["epoch"], f"{arm} descriptive outcomes differ")
        diagnostic = next(item for item in cpu["clipping_and_updates"][arm]["epochs"] if item["epoch"] == 8)
        require(cpu["clipping_and_updates"][arm]["trace_sha256"] == pins[rel + "events.jsonl"]["sha256"]
                and diagnostic["clip_fraction"] == 1.0 and diagnostic["updates"] == 595
                and pilot["optimizer"]["gradient_clip_norm"] == 1.0, f"{arm} clip-1 baseline evidence differs")
        terminal = {**receipt["terminal"], "diagnostics": {
            "clip_fraction": diagnostic["clip_fraction"],
            "preclip_norm_quantiles_min_p50_p95_max": [
                diagnostic[f"preclip_global_norm_{suffix}"] for suffix in ("min", "median", "p95", "max")],
        }}
        out[arm] = {
            "run_id": f"archived-p2-010-seed502-{arm.replace('_', '-')}-clip1",
            "arm": arm, "seed": 502, "max_grad_norm": 1.0, "opening": initial,
            "terminal": terminal, "best_validation": best, "peak_accuracy": peak,
            "terminal_sha256": receipt["terminal_sha256"],
            "best_validation_sha256": receipt["terminal_sha256"] if best["epoch"] == 8 else None,
            "best_checkpoint_note": "Archived terminal is also the CE minimum" if best["epoch"] == 8
                                     else "P2-010 retained only epochs 7 and 8 recovery plus terminal inference weights",
            "elapsed_seconds": receipt["elapsed_seconds"], "numerics": {"optimizer_skips": 0, "nonfinite_updates": 0},
            "events_sha256": pins[rel + "events.jsonl"]["sha256"],
        }
    require(set(out) == set(old_plan["training"]["arms"]), "Archived arm coverage differs")
    return out


def verify_source_delta():
    frozen = git("diff", "--name-only", BASE, "HEAD").decode().splitlines()
    require(set(frozen) == {"mtp/train.py", "mtp/calibrated.py", "mtp/clip_ablation.py", "tools/clip_job.py",
                            "tools/clip_review.py", "tools/build_clip.py", "tests/test_clip_ablation.py"},
            "Unexpected source changes from P2-010")
    for path, before, after in (
        ("mtp/train.py", b"precision, lambda_aux):", b"precision, lambda_aux, *, max_grad_norm=1.0):"),
        ("mtp/calibrated.py", b'has_aux_targets, *, tau=TAU):\n    """Use',
         b'has_aux_targets, *, tau=TAU, max_grad_norm=1.0):\n    """Use'),
    ):
        previous = git("cat-file", "blob", f"{BASE}:{path}")
        expected = previous.replace(before, after).replace(b"clip_grad_norm_(model.parameters(), 1.0,",
                                                          b"clip_grad_norm_(model.parameters(), max_grad_norm,")
        require(git("cat-file", "blob", f"HEAD:{path}") == expected,
                "Objective or optimizer changed beyond the clipping keyword with its frozen default")


def build(output, pilot_dir, plan):
    names = ("__init__.py", "data.py", "model.py", "controller.py", "train.py", "recovery.py", "pilot.py",
             "calibrated.py", "long_horizon.py", "clip_ablation.py")
    sources = {f"mtp/{name}": git("cat-file", "blob", f"HEAD:mtp/{name}") for name in names}
    sources.update({
        "phase2.json": git("cat-file", "blob", "HEAD:experiments/phase2.json"),
        "pilot_job.py": (pilot_dir / "pilot_job.py").read_bytes(),
        "pilot_preregistration.json": (pilot_dir / "pilot_preregistration.json").read_bytes(),
        "registration.json": dump(plan),
        **{name: git("cat-file", "blob", f"HEAD:tools/{name}") for name in ("clip_job.py", "clip_review.py")},
    })
    require(sha(sources["pilot_job.py"]) == read(pilot_dir / "source_build.json")["members"]["pilot_job.py"],
            "Frozen Kaggle runtime verifier differs")
    bundle = BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for name, body in sources.items():
            if name.endswith(".py"):
                compile(body, name, "exec")
            package.writestr(name, body)
    payload = bundle.getvalue()
    constants = {"PAYLOAD": base64.b64encode(payload).decode(), "SOURCE_SHA": sha(payload),
        "SOURCE_FILES": {name: sha(body) for name, body in sources.items()}, "COMMIT": plan["source_commit"],
        "INPUT_SHA": plan["input_manifest_sha256"], "REG_SHA": sha(sources["registration.json"]),
        "TIMEOUT": plan["timeout_seconds"]}
    template = (pilot_dir / "gpu_bootstrap.py.txt").read_text(encoding="utf-8-sig")
    prefix = (template[:template.index("    driver = [")].replace("/kaggle/working/pilot", "/kaggle/working/p2-011b")
              .replace("/tmp/aie417-p2-007b", "/tmp/aie417-p2-011b"))
    tail = """    driver = [str(py), "-B", "-u", str(source / "clip_job.py"), str(source), str(out),
              REG_SHA, str(started + TIMEOUT - 450)]
    with (out / "driver.log").open("x", encoding="utf-8") as log:
        run = subprocess.run(driver, env=env, cwd=source, stdout=log, stderr=subprocess.STDOUT,
                             check=False, timeout=max(1, started + TIMEOUT - 370 - time.monotonic()))
    boot.update(driver_exit_code=run.returncode, status="complete" if run.returncode == 0 else "incomplete")
except Exception as exc:
    boot["error"] = f"{type(exc).__name__}: {exc}"
finally:
    boot.update(finished_utc=utc(), elapsed_seconds=time.monotonic()-started, registration_sha256=REG_SHA)
    (out / "bootstrap.json").write_text(json.dumps(boot, indent=2) + "\\n", encoding="utf-8")
    if "source" in globals() and (source / "registration.json").is_file():
        shutil.copyfile(source / "registration.json", out / "registration.json")
    files = {}
    for path in sorted(out.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(out).as_posix()] = {"bytes": path.stat().st_size,
                    "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    (out / "manifest.json").write_text(json.dumps({"task": "P2-011B", "registration_sha256": REG_SHA,
                                                      "files": files}, indent=2) + "\\n", encoding="utf-8")
    import zipfile
    with zipfile.ZipFile(out / "P2-011B_Scientific_Evidence.zip", "x", compression=zipfile.ZIP_DEFLATED) as review:
        review.write(out / "manifest.json", "manifest.json")
        for name in files:
            if name.endswith((".json", ".csv", ".jsonl", ".log")):
                review.write(out / name, name)
    archive = out / "P2-011B_Scientific_Evidence.zip"
    with archive.open("rb") as stream:
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(archive_sha + "  " + archive.name + "\\n", encoding="ascii")
    print(boot, flush=True)
"""
    source = "\n".join(f"{key} = {value!r}" for key, value in constants.items()) + "\n\n" + prefix + tail
    compile(source, "clipping.ipynb", "exec")
    kernel = output / "kernel"
    kernel.mkdir(exist_ok=False)
    metadata = {"id": REF, "title": "AIE417 P2-011B Clipping Ablation", "code_file": "clipping.ipynb",
        "kernel_type": "notebook", "language": "python", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [plan["dataset_source"]], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata":
        {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"}},
        "cells": [{"id": "p2-011b", "cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": source.splitlines(keepends=True)}]}
    save(kernel / "kernel-metadata.json", metadata)
    save(kernel / "clipping.ipynb", notebook)
    del constants["PAYLOAD"]
    save(output / "build_receipt.json", {**constants, "source_cell_sha256": sha(source.encode()),
        "notebook_sha256": sha(dump(notebook)), "metadata_sha256": sha(dump(metadata)),
        "compatibility_base_commit": BASE})
    (output / "implementation.patch").write_bytes(git("diff", "--binary", BASE, "HEAD"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    require(not git("status", "--porcelain").strip(), "Use committed source")
    verify_source_delta()
    output, inputs = args.output, args.inputs
    old = output.parent / "AIE417_P2-010_Overnight"
    pilot_dir = output.parent / "AIE417_P2-007B_Pilot_Review"
    old_plan = read(old / "registration.json")
    audit = read(old / "audit_summary_evidence_only.json")
    cpu = read(output.parent / "AIE417_P2-011A_Review/cpu_audit.json")
    pilot, _ = training_config(pilot_dir / "pilot_preregistration.json")
    manifest_path = inputs / "input_manifest.json"
    manifest = read(manifest_path)
    require(sha(manifest_path.read_bytes()) == old_plan["input_manifest_sha256"]
            and manifest["allowed_splits"] == ["train", "validation"], "Frozen input manifest differs")
    for name, pins in manifest["files"].items():
        body = (inputs / name).read_bytes()
        require(len(body) == pins["bytes"] and sha(body) == pins["sha256"], f"Frozen input differs: {name}")
    train = PackedSplit(inputs, "train")
    expected_orders = {str(seed): order(train, seed) for seed in (502, 503)}
    require(expected_orders["502"] == old_plan["historical_order"], "Seed-502 order differs from the archived control")
    recipe = old_plan["training"]
    require((recipe["seed"], recipe["epochs"], recipe["initial_lr"], recipe["batch_size"], recipe["sequence_length"],
             recipe["precision"], recipe["updates_per_arm"]) == (502, 8, 5e-5, 32, 128, "fp16", 4760)
             and old_plan["allowed_splits"] == ["train", "validation"], "Original recipe differs")
    reference = baseline(old, old_plan, audit, cpu, pilot)
    limits = {"base_ntp": (1850, 1470), "standard_mtp": (2550, 2030),
              "ga_mtp_v1": (3100, 2450), "calibrated_ga_mtp_v2": (3100, 2450)}
    runs = {}
    for arm, seed, clip in (
        ("base_ntp", 502, 5), ("base_ntp", 503, 1), ("base_ntp", 503, 5), ("standard_mtp", 502, 5),
        ("ga_mtp_v1", 502, 5), ("calibrated_ga_mtp_v2", 502, 5),
    ):
        runs[f"seed{seed}-{arm.replace('_', '-')}-clip{clip}"] = {
            "arm": arm, "seed": seed, "max_grad_norm": float(clip), "budget_seconds": limits[arm][0],
            "start_floor_seconds": limits[arm][1],
        }
    plan = {
        "task": "P2-011B", "registered_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git("rev-parse", "HEAD").decode().strip(), "baseline_commit": BASE,
        "baseline_kernel": audit["provider"]["training"]["versioned_reference"],
        "baseline_receipt_sha256": sha((old / "audit_summary_evidence_only.json").read_bytes()),
        "baseline_manifest_sha256": audit["provider"]["training"]["manifest_sha256"],
        "baseline_registration_sha256": audit["provider"]["training"]["registration_sha256"],
        "baseline_502": reference, "epoch_order": expected_orders,
        "training": {key: recipe[key] for key in ("arms", "epochs", "initial_lr", "updates_per_arm", "batch_size",
                     "sequence_length", "precision", "hardware", "lr_semantics")},
        "optimizer": pilot["optimizer"], "input_manifest_sha256": old_plan["input_manifest_sha256"],
        "dataset_source": old_plan["training_input_dataset"], "allowed_splits": ["train", "validation"],
        "model": {"id": MODEL_ID, "model_and_tokenizer_revision": MODEL_REVISION},
        "endpoint": "full-validation Head 1 after epoch 8", "valid_targets": 245511,
        "best_checkpoint": "Retain earliest strict minimum CE over the opening and epochs 1–8; also retain terminal and latest recovery.",
        "peak_accuracy": "Report earliest maximum accuracy over opening and epochs 1–8.",
        "cohort_start_floor_seconds": 12200, "timeout_seconds": 15300, "runs": runs,
        "resource_estimate_seconds_from_p2_010_arms": sum(reference[r["arm"]]["elapsed_seconds"] for r in runs.values()),
        "acceptance": {"ntp_seeds": [502, 503], "strictly_favorable_ce_both_seeds": True,
                       "mean_ce_reduction_minimum": 0.02, "mean_accuracy_gain_minimum_percentage_points": 0.20,
                       "optimizer_skips": 0, "nonfinite_optimizer_updates": 0},
        "inference_scope": "MTP pairs are separate, seed-502-only exploratory comparisons.",
        "automatic_retries_or_followup": False,
    }
    require(sum(r["budget_seconds"] for r in runs.values()) + 450 < plan["timeout_seconds"], "Aggregate GPU cap")
    save(output / "registration.json", plan)
    build(output, pilot_dir, plan)
    print("Verified and matched four archived controls. Sealed six new arms, including two identical seed-503 opening policies.")


if __name__ == "__main__":
    main()

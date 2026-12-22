"""Verify the existing official Phase 2 validation and training evidence."""
from collections import Counter
import hashlib
import json
import math


SHARDS = (
    (417, "evidence-lane-a/p2-003-s417-lane-a", 2, ("ntp", "mtp", "ga_mtp")),
    (417, "evidence-lane-b/p2-003-s417-lane-b", 1, ("alignment_only", "magnitude_cap_only")),
    (418, "evidence-lane-a/p2-003-s418-lane-a", 1, ("ga_mtp", "magnitude_cap_only")),
    (418, "evidence-lane-b/p2-003-s418-lane-b", 1, ("ntp", "mtp", "alignment_only")),
    (419, "evidence-lane-a/p2-003-s419-lane-a", 1, ("ntp", "mtp", "magnitude_cap_only")),
    (419, "evidence-lane-b/p2-003-s419-lane-b", 1, ("ga_mtp", "alignment_only")),
)


def require(condition, context, issue):
    if not condition:
        raise ValueError(f"{context}: {issue}")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact(path, root, digest=None):
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
            "sha256": digest or sha256_file(path)}


def validate_score(score, denominator, context):
    ce, ppl, accuracy = (score[k] for k in ("cross_entropy", "perplexity", "top1_accuracy"))
    correct = score["correct"]
    require(all(math.isfinite(x) for x in (ce, ppl, accuracy))
            and ce >= 0 and ppl >= 1 and math.isclose(ce, math.log(ppl), abs_tol=1e-10),
            context, "nonfinite or inconsistent validation loss")
    require(score["valid_targets"] == denominator and type(correct) is int
            and 0 <= correct <= denominator and math.isclose(accuracy, correct / denominator),
            context, "invalid validation denominator or accuracy")


def event_evidence(path, metrics, context):
    counts = Counter()
    final = None
    checkpoints = []
    updates = metrics["history"]
    epochs = metrics["epochs"]
    cursor = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            kind = event.pop("event")
            utc = event.pop("utc")
            counts[kind] += 1
            if kind == "update":
                require(cursor < len(updates) and event == updates[cursor], context,
                        f"update event differs at update {cursor + 1}")
                cursor += 1
            elif kind == "resumed":
                cursor = event["update"]
            elif kind == "epoch_validated":
                epoch = event["epoch"]
                require(1 <= epoch <= len(epochs) and event == epochs[epoch - 1], context,
                        f"epoch event differs at epoch {epoch}")
                checkpoints.append(epoch)
            elif kind == "initial_checkpoint_identity":
                require(event == {"initial_backbone_sha256": metrics["initial_backbone_sha256"],
                                  "source_commit": metrics["provenance"]["source_commit"]},
                        context, "initial identity in events differs from metrics")
            elif kind == "initial_validation":
                require(event == metrics["initial_validation"], context, "initial validation event differs")
            elif kind == "completed":
                require(event == {"update": metrics["optimizer_updates"],
                                  "tokens_processed": metrics["tokens_processed"],
                                  "validation": metrics["validation"]},
                        context, "completion event differs from metrics")
                final = utc
    require(counts["completed"] == 1 and cursor == len(updates)
            and checkpoints == list(range(1, len(epochs) + 1))
            and counts["initial_checkpoint_identity"] == counts["initial_validation"] == 1
            and counts["resumed"] == len(metrics["resume_segments"]),
            context, "event history is incomplete or conflicts with metrics")
    require(not any(counts[k] for k in ("failed", "paused", "interrupted", "skipped_batch")),
            context, "failure, interruption, or skipped batch recorded in event history")
    return {"event_counts": dict(counts), "completed_utc": final,
            "skipped_batch_events": counts["skipped_batch"], "failure_events": counts["failed"],
            "interruption_events": counts["interrupted"] + counts["paused"],
            "resume_segments": metrics["resume_segments"]}


def verify_run(record, plan, phase1, context):
    m = record["metrics"]
    epochs, history = m["epochs"], m["history"]
    budget, steps, targets = (plan[k] for k in (
        "nonpadding_tokens_per_epoch", "updates_per_epoch", "validation_targets"))
    require(set(m["data"]["splits"]) == {"train", "validation"}
            and all(m["data"].get(k) == value for k, value in phase1["data"].items()),
            context, "data metadata differs from the pinned train/validation pipeline")
    require(m["initial_backbone_sha256"] == phase1["initial_backbone_sha256"], context,
            "starting backbone differs from Phase 1")
    require(set(m["prepared_sha256"]) == {"train", "validation"}
            and all(len(bytes.fromhex(h)) == 32 for h in m["prepared_sha256"].values()), context,
            "prepared dataset hashes incomplete")
    require({k: m["config"].get(k) for k in ("eval_batches", "initial_validation", "no_checkpoint",
                                           "checkpoint_every", "keep")}
            == {"eval_batches": None, "initial_validation": True, "no_checkpoint": False,
                "checkpoint_every": 1000, "keep": 2}, context, "evaluation or recovery config differs")
    for key in ("hardware", "cuda_runtime", "python", "packages"):
        require(m["provenance"][key] == plan["software"][key], context, f"unexpected runtime {key}")
    aux_params = 0 if record["variant"] == "ntp" else 589824
    require(m["additional_parameters"] == aux_params and m["trainable_parameters"] == 81912576 + aux_params,
            context, "unexpected trainable parameter count")
    validate_score(m["initial_validation"], targets, context)
    require(all(math.isfinite(m[k]) and m[k] > 0 for k in (
        "training_seconds", "elapsed_wall_seconds", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes"))
        and m["elapsed_wall_seconds"] >= m["training_seconds"]
        and m["peak_cuda_reserved_bytes"] >= m["peak_cuda_allocated_bytes"],
        context, "invalid elapsed time or peak memory")
    previous = 0
    for i, row in enumerate(history, 1):
        epoch_index, batch = divmod(i - 1, steps)
        require((row["update"], row["epoch"], row["batch"], row["fp16_loss_scale"])
                == (i, epoch_index + 1, batch, 128), context, f"update order or FP16 scale differs at {i}")
        require(previous < row["tokens_processed"] <= previous + 32 * 128
                and math.isfinite(row["head1_loss"]) and math.isfinite(row["loss"])
                and all(not isinstance(v, float) or math.isfinite(v) for v in row.values()),
                context, f"invalid token cursor or nonfinite update fields at {i}")
        if aux_params and record["variant"] != "mtp":
            cosine, ratio = row["gradient_cosine"], row["magnitude_ratio"]
            require((cosine is None or -1 <= cosine <= 1)
                    and (ratio is None or ratio >= 0) and 0 <= row["dynamic_lambda"] <= 0.5,
                    context, f"invalid controller values at {i}")
            cap_applies = record["variant"] != "alignment_only" and ratio is not None
            expected_cap = ratio < 1 if cap_applies else None
            require(row["magnitude_cap_binds"] is expected_cap, context, f"inconsistent cap flag at {i}")
        previous = row["tokens_processed"]
        if batch == steps - 1:
            require(previous == (epoch_index + 1) * budget, context, f"incorrect epoch {epoch_index + 1} budget")
    for i, row in enumerate(epochs, 1):
        validate_score(row["validation"], targets, f"{context} epoch {i}")
        require((row["epoch"], row["optimizer_updates"], row["nonpadding_tokens"])
                == (i, i * steps, i * budget), context, "invalid epoch cursor")
    require(m["validation"] == epochs[-1]["validation"]
            and m["training_seconds"] == epochs[-1]["training_seconds"], context,
            "terminal metrics differ from epoch 30")


def verify_evidence(runs, plan, phase1, preliminary):
    """Cross-check locally retained evidence against each published shard inventory."""
    rows = []
    shards = []
    reference_hashes = {r["source_artifact_sha256"] for r in preliminary["runs"]}
    orders = {}
    for seed, ref, version, variants in SHARDS:
        root = runs[seed, variants[0]]["path"].parents[3]
        listing_file = root / "published_files.json"
        receipt_file = root / "phase2" / "status.json"
        listing, receipt = load_json(listing_file), load_json(receipt_file)
        published = set(listing["files"])
        require(listing["kernel"] == ref and listing["version"] == version
                and len(published) == len(listing["files"]) and "phase2/status.json" in published,
                ref, "published listing does not match the registered shard")
        require(receipt["mode"] == "official" and receipt["status"] == "complete"
                and [item["variant"] for item in receipt["runs"]] == list(variants)
                and all(receipt["software"].get(k) == v for k, v in plan["software"].items()),
                ref, "shard receipt or runtime differs from the official plan")
        shards.append({"kernel": ref, "version": version, "seed": seed, "variants": list(variants),
                       "listing_observed_utc": listing["observed_utc"], "software": receipt["software"],
                       "completion_receipt": artifact(receipt_file, root),
                       "published_listing": artifact(listing_file, root), "status": receipt["status"]})
        for completed in receipt["runs"]:
            variant = completed["variant"]
            context = f"{seed}/{variant}"
            record = runs[seed, variant]
            verify_run(record, plan, phase1, context)
            m = record["metrics"]
            expected = {"seed": seed, "variant": variant, "status": "complete", "epochs": plan["epochs"],
                        "updates": m["optimizer_updates"], "training_seconds": m["training_seconds"],
                        "validation_perplexity": m["validation"]["perplexity"]}
            require(completed == expected and receipt["software"]["source_commit"] == m["provenance"]["source_commit"],
                    context, "shard completion receipt disagrees with run metrics")
            require(seed == 419 or record["sha256"] in reference_hashes, context,
                    "metrics differ from the preserved preliminary evidence")
            require(m["prepared_sha256"] == runs[417, "ntp"]["metrics"]["prepared_sha256"], context,
                    "prepared data hashes differ across runs")
            cursor = [u["tokens_processed"] for u in m["history"]]
            require(cursor == orders.setdefault(seed, cursor), context,
                    "per-update nonpadding token cursor differs within seed")
            metrics_file = record["path"]
            event_file = metrics_file.with_name("events.jsonl")
            prefix = f"phase2/seed-{seed}/{variant}/"
            checkpoint = prefix + "checkpoint.pt"
            require(metrics_file.relative_to(root).as_posix() == prefix + "metrics.json"
                    and {checkpoint, prefix + "metrics.json", prefix + "events.jsonl"} <= published,
                    context, "published metrics, event log, or terminal checkpoint missing")
            rows.append({
                "seed": seed, "variant": variant, "kernel": ref, "version": version, "verification": "passed",
                "configuration": m["config"], "provenance": m["provenance"], "loss_scale": 128,
                "epochs": len(m["epochs"]), "updates": m["optimizer_updates"],
                "tokens_processed": m["tokens_processed"], "terminal_validation": m["validation"],
                "initial_backbone_sha256": m["initial_backbone_sha256"],
                "prepared_sha256": m["prepared_sha256"],
                "metrics": artifact(metrics_file, root, record["sha256"]), "events": artifact(event_file, root),
                **event_evidence(event_file, m, context),
                "terminal_checkpoint": {"published": True, "path": checkpoint, "byte_integrity": "unverified"},
                "published_recovery_checkpoints": sorted(p for p in published if p.startswith(prefix + "recovery/")),
            })
    return {"run_count": len(rows), "shards": shards, "runs": rows}

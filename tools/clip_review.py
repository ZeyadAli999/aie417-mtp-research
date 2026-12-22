"""Build the preregistered P2-011B comparisons from completed arm receipts."""
import csv
import statistics

from mtp.pilot import require
from mtp.recovery import atomic_json, sha256_file


VALIDATION_FIELDS = ("cross_entropy", "perplexity", "top1_accuracy")


def acceptance(pairs):
    if len(pairs) != 2 or {row["seed"] for row in pairs} != {502, 503}:
        return {"status": "incomplete"}
    cuts = [-row["clip5_minus_clip1"]["cross_entropy"] for row in pairs]
    gains = [row["clip5_minus_clip1"]["top1_accuracy"] for row in pairs]
    stable = all(row["zero_nonfinite_and_skipped"] for row in pairs)
    mean_reduction = statistics.mean(cuts)
    mean_gain = statistics.mean(gains)
    return {
        "status": "passed" if all(cut > 0 for cut in cuts) and mean_reduction >= .02 and mean_gain >= .002 and stable
                  else "did_not_pass",
        "ce_reduction_each_seed": cuts, "mean_ce_reduction": mean_reduction,
        "mean_accuracy_gain_percentage_points": 100 * mean_gain,
        "zero_nonfinite_and_skipped": stable,
    }


def contrast(left, right):
    require(left["arm"] == right["arm"] and left["seed"] == right["seed"]
            and left["max_grad_norm"] == 1.0 and right["max_grad_norm"] == 5.0, "Pair identity differs")
    first, second = left["terminal"]["validation"], right["terminal"]["validation"]
    require(first["valid_targets"] == second["valid_targets"] == 245511, "Pair validation targets differ")
    return {
        "arm": left["arm"], "seed": left["seed"], "clip1_run": left["run_id"], "clip5_run": right["run_id"],
        "clip1_terminal": first, "clip5_terminal": second,
        "clip5_minus_clip1": {name: second[name] - first[name] for name in VALIDATION_FIELDS},
        "zero_nonfinite_and_skipped": all(row["numerics"] == {"optimizer_skips": 0, "nonfinite_updates": 0}
                                           for row in (left, right)),
    }


def check_receipt(path, spec, row):
    for key in ("arm", "seed", "max_grad_norm"):
        require(row[key] == spec[key], "Completed arm settings differ")
    require(row["status"] == "complete" and row["terminal"]["epoch"] == 8
            and row["terminal"]["updates"] == 4760 and row["terminal"]["end_learning_rate"] == 0.0
            and row["terminal"]["validation"]["valid_targets"] == 245511
            and row["numerics"] == {"optimizer_skips": 0, "nonfinite_updates": 0}, "Arm terminal acceptance gate")
    require(sha256_file(path / "checkpoint.pt") == row["terminal_sha256"]
            and sha256_file(path / "best_validation.pt") == row["best_validation_sha256"], "Arm checkpoint hashes differ")
    require(0 <= row["best_validation"]["epoch"] <= 8
            and row["best_validation"]["validation"]["cross_entropy"] <= row["terminal"]["validation"]["cross_entropy"]
            and row["peak_accuracy"]["validation"]["top1_accuracy"] >= row["terminal"]["validation"]["top1_accuracy"],
            "Best-validation or peak accuracy differs")


def summaries(out, plan, complete):
    ntp, mtp = [], []
    rows = [*plan["baseline_502"].values(), *complete.values()]
    for arm, baseline in plan["baseline_502"].items():
        key = f"seed502-{arm.replace('_', '-')}-clip5"
        if key in complete:
            result = contrast(baseline, complete[key])
            (ntp if arm == "base_ntp" else mtp).append(result)
    pair = ("seed503-base-ntp-clip1", "seed503-base-ntp-clip5")
    if all(key in complete for key in pair):
        ntp.append(contrast(*(complete[key] for key in pair)))
    atomic_json(out / "comparisons.json", {
        "status": "complete" if len(complete) == len(plan["runs"]) else "incomplete",
        "endpoint": "epoch_8", "paired_ntp": ntp, "ntp_decision": acceptance(ntp),
        "single_seed_exploratory_mtp": mtp,
        "run_receipts": {row["run_id"]: row for row in rows},
    })
    path = out / "validation_endpoints.csv"
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=[
            "run_id", "arm", "seed", "max_grad_norm", "terminal_ce", "terminal_perplexity", "terminal_accuracy",
            "best_ce_epoch", "best_ce", "best_perplexity", "best_ce_checkpoint_accuracy",
            "peak_accuracy_epoch", "peak_accuracy", "terminal_clip_fraction", "terminal_preclip_norm_median",
            "optimizer_skips", "nonfinite_updates", "elapsed_seconds", "peak_allocated_bytes", "peak_reserved_bytes",
            "best_validation_sha256", "terminal_sha256",
        ])
        writer.writeheader()
        for row in rows:
            terminal = row["terminal"]
            best = row["best_validation"]
            diag = terminal["diagnostics"]
            writer.writerow({
                **{key: row[key] for key in ("run_id", "arm", "seed", "max_grad_norm", "elapsed_seconds", "terminal_sha256")},
                "terminal_ce": terminal["validation"]["cross_entropy"], "terminal_perplexity": terminal["validation"]["perplexity"],
                "terminal_accuracy": terminal["validation"]["top1_accuracy"], "best_ce_epoch": best["epoch"],
                "best_ce": best["validation"]["cross_entropy"], "best_perplexity": best["validation"]["perplexity"],
                "best_ce_checkpoint_accuracy": best["validation"]["top1_accuracy"],
                "peak_accuracy_epoch": row["peak_accuracy"]["epoch"], "peak_accuracy": row["peak_accuracy"]["validation"]["top1_accuracy"],
                "terminal_clip_fraction": diag["clip_fraction"],
                "terminal_preclip_norm_median": diag["preclip_norm_quantiles_min_p50_p95_max"][1],
                **row["numerics"], "peak_allocated_bytes": terminal["peak_cuda_allocated_bytes"],
                "peak_reserved_bytes": terminal["peak_cuda_reserved_bytes"], "best_validation_sha256": row.get("best_validation_sha256"),
            })

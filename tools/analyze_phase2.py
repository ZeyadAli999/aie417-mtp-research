"""Summarize verified Phase 2 Kaggle runs and render preliminary figures."""
import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .phase2_evidence import load_json, sha256_file, verify_evidence
else:
    from phase2_evidence import load_json, sha256_file, verify_evidence


ROOT = Path(__file__).resolve().parents[1]
PLAN_COMMIT = "fe272597e4df7c20bba46cb81e2b7b16725c9915"
VARIANTS = {
    "ntp": "Base NTP",
    "mtp": "Standard MTP",
    "ga_mtp": "GA-MTP",
    "alignment_only": "Alignment only",
    "magnitude_cap_only": "Magnitude cap only",
}
ADAPTIVE = ("ga_mtp", "alignment_only", "magnitude_cap_only")
SEEDS = (417, 418, 419)
SELECTED_EPOCHS = (1, 5, 10, 15, 20, 30)
COLORS = {
    "ntp": "#0072B2",
    "mtp": "#D55E00",
    "ga_mtp": "#009E73",
    "alignment_only": "#CC79A7",
    "magnitude_cap_only": "#E69F00",
}


def default_input_root():
    override = os.environ.get("AIE417_KAGGLE_RESULTS")
    if override:
        return Path(override)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / "AIE417-Kaggle" / "results"
    return ROOT / "results" / "phase2" / "kaggle_outputs"


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def mean(values):
    return statistics.fmean(values) if values else None


def median(values):
    return statistics.median(values) if values else None


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def add_stats(values, prefix):
    return {
        f"{prefix}_min": min(values, default=None),
        f"{prefix}_max": max(values, default=None),
        f"{prefix}_mean": mean(values),
        f"{prefix}_median": median(values),
        f"{prefix}_p10": percentile(values, 0.10),
        f"{prefix}_p90": percentile(values, 0.90),
    }


def controller_summary(updates, variant):
    if variant not in ADAPTIVE:
        return None
    cosine = [u["gradient_cosine"] for u in updates if finite(u.get("gradient_cosine"))]
    ratio = [u["magnitude_ratio"] for u in updates if finite(u.get("magnitude_ratio"))]
    primary_norm = [u["hidden_primary_grad_norm"] for u in updates
                    if finite(u.get("hidden_primary_grad_norm"))]
    auxiliary_norm = [u["hidden_aux_grad_norm"] for u in updates
                      if finite(u.get("hidden_aux_grad_norm"))]
    lambdas = [u["dynamic_lambda"] for u in updates if finite(u.get("dynamic_lambda"))]
    cap = [u["magnitude_cap_binds"] for u in updates
           if isinstance(u.get("magnitude_cap_binds"), bool)]
    defined = len(cosine)
    cosine_rows = sum("gradient_cosine" in u for u in updates)
    positive = sum(v > 0 for v in cosine)
    zero_count = sum(v == 0 for v in lambdas)
    reasons_recorded = any("zero_weight_reason" in u for u in updates)
    result = {
        "cosine_record_count": cosine_rows or None,
        "updates_with_defined_cosine": defined if cosine_rows else None,
        "updates_with_undefined_cosine": cosine_rows - defined if cosine_rows else None,
        "undefined_cosine_fraction": (cosine_rows - defined) / cosine_rows if cosine_rows else None,
        "positive_alignment_count": positive if defined else None,
        "positive_alignment_fraction": positive / defined if defined else None,
        "dynamic_lambda_record_count": len(lambdas) or None,
        "zero_lambda_count": zero_count if lambdas else None,
        "zero_lambda_fraction": zero_count / len(lambdas) if lambdas else None,
        "zero_weight_reasons": dict(Counter(u["zero_weight_reason"] for u in updates
                                           if u.get("zero_weight_reason"))) if reasons_recorded else None,
        "magnitude_cap_activation_count": sum(cap) if cap else None,
        "magnitude_cap_activation_denominator": len(cap) or None,
        "magnitude_cap_binding_fraction": sum(cap) / len(cap) if cap else None,
    }
    result.update(add_stats(cosine, "gradient_cosine"))
    result.update(add_stats(ratio, "primary_to_scaled_aux_norm_ratio"))
    result.update(add_stats(primary_norm, "hidden_primary_grad_norm"))
    result.update(add_stats(auxiliary_norm, "hidden_aux_grad_norm"))
    result.update(add_stats(lambdas, "dynamic_lambda"))
    return result


def verify_and_load(path):
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    config = metrics.get("config", {})
    seed = config.get("seed")
    variant = config.get("variant")
    if seed not in SEEDS or variant not in VARIANTS:
        return None
    provenance = metrics.get("provenance", {})
    if provenance.get("source_commit") != PLAN_COMMIT or provenance.get("tracked_tree_dirty") is not False:
        raise ValueError(f"{path}: run does not match the clean frozen Phase 2 source revision")
    expected_config = {
        "epochs": 30,
        "batch_size": 32,
        "precision": "fp16",
        "device": "cuda",
        "lr": 0.0001,
        "weight_decay": 0.01,
        "lambda_aux": 0.5,
    }
    for key, value in expected_config.items():
        if config.get(key) != value:
            raise ValueError(f"{path}: config {key}={config.get(key)!r}, expected {value!r}")
    data = metrics.get("data", {})
    if (data.get("sequence_length") != 128
            or data.get("model_revision") != "2290a62682d06624634c1f46a6ad5be0f47f38aa"
            or data.get("splits", {}).get("validation", {}).get("head1_targets") != 245511):
        raise ValueError(f"{path}: data/model revision differs from the frozen Phase 2 plan")
    epochs = metrics.get("epochs", [])
    updates = metrics.get("history", [])
    complete = (
        len(epochs) == 30
        and [entry.get("epoch") for entry in epochs] == list(range(1, 31))
        and metrics.get("optimizer_updates") == 17850
        and len(updates) == 17850
        and metrics.get("tokens_processed") == 71811120
        and metrics.get("validation", {}).get("valid_targets") == 245511
        and provenance.get("hardware") == "Tesla T4"
    )
    return {
        "seed": seed,
        "variant": variant,
        "path": path,
        "sha256": sha256_file(path),
        "metrics": metrics,
        "complete": complete,
    }


def discover(input_roots, require_all=False):
    candidates = {}
    found_paths = set()
    for root in input_roots:
        if not root.exists():
            continue
        for path in root.rglob("metrics.json"):
            resolved = path.resolve()
            if resolved in found_paths:
                continue
            found_paths.add(resolved)
            record = verify_and_load(path)
            if record is None:
                continue
            key = (record["seed"], record["variant"])
            if key in candidates and (require_all or candidates[key]["sha256"] != record["sha256"]):
                raise ValueError(f"Duplicate run artifacts for seed/configuration {key}")
            candidates[key] = record
    complete = {}
    cohort_coverage = {}
    for seed in SEEDS:
        present = []
        for variant in VARIANTS:
            record = candidates.get((seed, variant))
            if record and record["complete"]:
                complete[(seed, variant)] = record
                present.append(variant)
        cohort_coverage[str(seed)] = {
            "complete_variants_found": present,
            "missing_or_incomplete_variants": [v for v in VARIANTS if v not in present],
            "cohort_included": len(present) == len(VARIANTS),
        }
    eligible_seeds = [seed for seed in SEEDS
                      if cohort_coverage[str(seed)]["cohort_included"]]
    if 417 not in eligible_seeds:
        raise ValueError("All five complete seed-417 metrics.json files are required")
    if require_all and eligible_seeds != list(SEEDS):
        missing = {seed: row["missing_or_incomplete_variants"] for seed, row in cohort_coverage.items()
                   if not row["cohort_included"]}
        raise ValueError(f"Final analysis requires all 15 runs; missing or incomplete: {missing}")
    selected = {key: value for key, value in complete.items() if key[0] in eligible_seeds}
    return selected, cohort_coverage


def per_epoch_rows(record):
    metrics = record["metrics"]
    variant = record["variant"]
    updates = metrics["history"]
    epochs = metrics["epochs"]
    rows = []
    previous_seconds = 0.0
    for result in epochs:
        epoch = result["epoch"]
        batch_updates = [entry for entry in updates if entry.get("epoch") == epoch]
        validation = result["validation"]
        row = {
            "seed": record["seed"],
            "variant": variant,
            "epoch": epoch,
            "cross_entropy": validation["cross_entropy"],
            "perplexity": validation["perplexity"],
            "top1_accuracy": validation["top1_accuracy"],
            "training_primary_ce_mean": mean([u["head1_loss"] for u in batch_updates
                                                if finite(u.get("head1_loss"))]),
            "epoch_training_seconds": result["training_seconds"] - previous_seconds,
            "cumulative_training_seconds": result["training_seconds"],
            "validation_targets": validation["valid_targets"],
            "validation_correct": validation["correct"],
            "optimizer_updates": result["optimizer_updates"],
            "tokens_processed": result["nonpadding_tokens"],
            "peak_allocated_gib": result["peak_cuda_allocated_bytes"] / (1024 ** 3),
            "peak_reserved_gib": result["peak_cuda_reserved_bytes"] / (1024 ** 3),
        }
        previous_seconds = result["training_seconds"]
        if variant in ADAPTIVE:
            row.update(controller_summary(batch_updates, variant))
        rows.append(row)
    return rows


def run_summary(record, rows):
    metrics = record["metrics"]
    ordered = sorted(rows, key=lambda row: row["epoch"])
    best = min(ordered, key=lambda row: row["perplexity"])
    terminal = ordered[-1]
    train_best = best["training_primary_ce_mean"]
    train_terminal = terminal["training_primary_ce_mean"]
    return {
        "seed": record["seed"],
        "variant": record["variant"],
        "label": VARIANTS[record["variant"]],
        "source_artifact_sha256": record["sha256"],
        "epochs": 30,
        "optimizer_updates": metrics["optimizer_updates"],
        "tokens_processed": metrics["tokens_processed"],
        "training_seconds": metrics["training_seconds"],
        "training_hours": metrics["training_seconds"] / 3600,
        "elapsed_seconds": metrics["elapsed_wall_seconds"],
        "trainable_parameters": metrics["trainable_parameters"],
        "additional_parameters": metrics["additional_parameters"],
        "validation_targets": metrics["validation"]["valid_targets"],
        "terminal_minus_best_perplexity": terminal["perplexity"] - best["perplexity"],
        "peak_allocated_gib": metrics["peak_cuda_allocated_bytes"] / (1024 ** 3),
        "peak_reserved_gib": metrics["peak_cuda_reserved_bytes"] / (1024 ** 3),
        "best_validation": {k: best[k] for k in ("epoch", "cross_entropy", "perplexity", "top1_accuracy")},
        "terminal_validation": {k: terminal[k] for k in ("epoch", "cross_entropy", "perplexity", "top1_accuracy")},
        "best_epoch_training_primary_ce_mean": train_best,
        "terminal_epoch_training_primary_ce_mean": train_terminal,
        "possible_overfitting_signal": (
            terminal["cross_entropy"] > best["cross_entropy"]
            and train_terminal is not None and train_best is not None and train_terminal < train_best
        ),
        "controller": controller_summary(metrics["history"], record["variant"]),
        "selected_epochs": [row for row in ordered if row["epoch"] in SELECTED_EPOCHS],
    }


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                          for key, value in row.items()} for row in rows)


def sample_stats(values):
    return {"n": len(values), "mean": mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None}


def terminal_rows(summaries):
    return [{
        "seed": run["seed"], "variant": run["variant"],
        **run["terminal_validation"], "valid_targets": run["validation_targets"],
        "best_epoch": run["best_validation"]["epoch"], "best_perplexity": run["best_validation"]["perplexity"],
        "terminal_minus_best_perplexity": run["terminal_minus_best_perplexity"],
        "training_primary_ce_at_best": run["best_epoch_training_primary_ce_mean"],
        "training_primary_ce_at_terminal": run["terminal_epoch_training_primary_ce_mean"],
        "possible_overfitting_signal": run["possible_overfitting_signal"],
        **{key: run[key] for key in ("training_seconds", "elapsed_seconds", "peak_allocated_gib",
                                    "peak_reserved_gib", "trainable_parameters", "additional_parameters")},
    } for run in summaries]


def paired_comparison(rows):
    by_run = {(r["seed"], r["variant"]): r["perplexity"] for r in rows}
    paired = []
    for seed in sorted({r["seed"] for r in rows}):
        standard = by_run[seed, "mtp"]
        ga = by_run[seed, "ga_mtp"]
        difference = ga - standard
        paired.append({"seed": seed, "standard_mtp_perplexity": standard, "ga_mtp_perplexity": ga,
                       "ga_minus_standard": difference, "absolute_difference": abs(difference),
                       "relative_difference_pct": 100 * difference / standard})
    return paired


def aggregate(rows, paired):
    by_variant = {}
    keys = ("perplexity", "cross_entropy", "top1_accuracy", "best_perplexity",
            "terminal_minus_best_perplexity", "training_seconds", "elapsed_seconds",
            "peak_allocated_gib", "peak_reserved_gib", "trainable_parameters", "additional_parameters")
    for variant in VARIANTS:
        runs = [r for r in rows if r["variant"] == variant]
        stats = {key: sample_stats([r[key] for r in runs]) for key in keys}
        stats["exp_mean_cross_entropy"] = math.exp(stats["cross_entropy"]["mean"])
        by_variant[variant] = stats
    primary = {key: sample_stats([r[key] for r in paired]) for key in paired[0] if key != "seed"}
    differences = [r["ga_minus_standard"] for r in paired]
    primary["seeds_favoring_ga"] = sum(d < 0 for d in differences)
    primary["seeds_favoring_standard"] = sum(d > 0 for d in differences)
    primary["seeds_tied"] = sum(d == 0 for d in differences)
    return {"by_variant": by_variant, "paired_primary": primary}


def cohort_points(rows, variant, metric):
    by_epoch = {}
    for epoch in range(1, 31):
        values = [row[metric] for row in rows
                  if row["variant"] == variant and row["epoch"] == epoch and finite(row.get(metric))]
        by_epoch[epoch] = (mean(values), statistics.stdev(values) if len(values) > 1 else None)
    return by_epoch


def trajectory(ax, rows, variant, metric, label, *, scale=1, linestyle=None, band=True):
    points = cohort_points(rows, variant, metric)
    epochs = list(points)
    values = [avg * scale if avg is not None else math.nan for avg, _ in points.values()]
    spread = [sd * scale if sd is not None else math.nan for _, sd in points.values()]
    style = linestyle or dict(zip(VARIANTS, ("-", "--", "-.", ":", (0, (5, 1, 1, 1)))))[variant]
    ax.plot(epochs, values, label=label, color=COLORS[variant], linestyle=style, linewidth=1.35)
    if band and any(finite(sd) for sd in spread):
        ax.fill_between(epochs, [a - b for a, b in zip(values, spread)],
                        [a + b for a, b in zip(values, spread)], color=COLORS[variant], alpha=0.12)
    ax.set(xlabel="Epoch", xticks=(1, 10, 20, 30), xlim=(1, 30))
    ax.grid(axis="y", alpha=0.25)


def finish_figure(fig, output, name, note, handles=(), labels=()):
    bottom = 0.21 if handles else 0.14
    fig.tight_layout(rect=(0, bottom, 1, 1), pad=0.8)
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.065),
                   ncol=len(handles), frameon=False, columnspacing=1.0)
    fig.text(0.5, 0.025, note, ha="center", fontsize=7.5)
    fig.savefig(output / f"{name}.png", dpi=320)
    fig.savefig(output / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def seed_points(ax, rows, metric, scale=1):
    seeds = sorted({r["seed"] for r in rows})
    for index, (variant, label) in enumerate(VARIANTS.items()):
        values = {r["seed"]: scale * r[metric] for r in rows if r["variant"] == variant}
        for j, seed in enumerate(seeds):
            ax.scatter(values[seed], index - 0.24 + j * 0.16,
                       color=COLORS[variant], marker=("o", "s", "^")[j], s=12, zorder=3)
        stats = sample_stats(list(values.values()))
        ax.errorbar(stats["mean"], index + 0.29, xerr=stats["sample_sd"], fmt="|",
                    color="#202020", capsize=2, markersize=5, linewidth=0.9, zorder=2)
    ax.set(yticks=list(range(len(VARIANTS))), yticklabels=list(VARIANTS.values()))
    ax.set_ylim(len(VARIANTS) - 0.5, -0.5)
    ax.grid(axis="x", alpha=0.25)


def render_figures(rows, terminal, paired, n, output):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
        "axes.titlesize": 9, "legend.fontsize": 7.5, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42,
    })
    note = f"n = {n} seeds per configuration. Lines show means; shading shows ±1 sample SD."
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65))
    for ax, (metric, label, scale) in zip(axes, (
        ("perplexity", "Validation perplexity", 1), ("cross_entropy", "Validation cross-entropy", 1),
        ("top1_accuracy", "Validation top-1 (%)", 100),
    )):
        ax.set_ylabel(label)
        for variant in VARIANTS:
            trajectory(ax, rows, variant, metric, VARIANTS[variant], scale=scale)
    finish_figure(fig, output, "validation_trajectories", note, *axes[0].get_legend_handles_labels())

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.6), sharey=True, sharex=True)
    for ax, (variant, label) in zip(axes.flat, VARIANTS.items()):
        trajectory(ax, rows, variant, "training_primary_ce_mean", "Train", linestyle="-")
        trajectory(ax, rows, variant, "cross_entropy", "Validation", linestyle="--")
        ax.set_title(label)
    axes[0, 0].set_ylabel("Head 1 cross-entropy")
    axes[1, 0].set_ylabel("Head 1 cross-entropy")
    for ax in axes[0]:
        ax.tick_params(axis="x", labelbottom=True)
    axes[1, 2].set_axis_off()
    finish_figure(fig, output, "training_validation", note, *axes[0, 0].get_legend_handles_labels())

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.4))
    for ax, (metric, ylabel, variants, scale) in zip(axes.flat, (
        ("gradient_cosine_mean", "Mean cosine", ADAPTIVE, 1),
        ("primary_to_scaled_aux_norm_ratio_median", "Median norm ratio", ADAPTIVE, 1),
        ("dynamic_lambda_mean", "Mean auxiliary weight λ", ADAPTIVE, 1),
        ("dynamic_lambda_mean", "Alignment mean λ (×1,000)", ADAPTIVE[:2], 1000),
    )):
        ax.set_ylabel(ylabel)
        for variant in variants:
            trajectory(ax, rows, variant, metric, VARIANTS[variant], scale=scale)
        if metric.endswith("ratio_median"):
            ax.axhline(1, color="#666666", linestyle=":", linewidth=0.8)
    axes[1, 0].set_ylim(bottom=0)
    finish_figure(fig, output, "controller_diagnostics", note, *axes[0, 0].get_legend_handles_labels())

    marker_note = "   ".join(f"{marker} {seed}" for marker, seed in zip(
        ("circle", "square", "triangle"), sorted({r["seed"] for r in terminal})))
    seed_note = f"n = {n}. Points show seeds ({marker_note}). Black bars show mean ±1 sample SD."
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7))
    for i, (ax, (metric, label, scale)) in enumerate(zip(axes, (
        ("perplexity", "Epoch 30 perplexity", 1), ("cross_entropy", "Epoch 30 cross-entropy", 1),
        ("top1_accuracy", "Epoch 30 top-1 (%)", 100),
    ))):
        seed_points(ax, terminal, metric, scale)
        ax.set_xlabel(label)
        if i:
            ax.tick_params(axis="y", labelleft=False)
    finish_figure(fig, output, "terminal_performance", seed_note)

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    differences = [r["ga_minus_standard"] for r in paired]
    ax.axvline(0, color="#666666", linewidth=0.8, linestyle="--")
    ax.hlines(range(n), 0, differences, color=COLORS["ga_mtp"], alpha=0.5)
    ax.scatter(differences, range(n), color=COLORS["ga_mtp"], s=22)
    stats = sample_stats(differences)
    ax.errorbar(stats["mean"], n, xerr=stats["sample_sd"], fmt="D",
                color="#202020", capsize=3, markersize=4, linewidth=0.9)
    ax.set(yticks=list(range(n + 1)), yticklabels=[str(r["seed"]) for r in paired] + ["Mean"],
           xlabel="GA-MTP minus Standard MTP perplexity")
    ax.invert_yaxis()
    finish_figure(fig, output, "paired_primary", f"n = {n} seeds. Mean error bar shows ±1 sample SD.")

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.75))
    for ax, (metric, label, scale) in zip(axes.flat, (
        ("training_seconds", "Active training (min)", 1 / 60),
        ("elapsed_seconds", "Elapsed training process (min)", 1 / 60),
        ("peak_allocated_gib", "Peak allocated GPU memory (GiB)", 1),
        ("peak_reserved_gib", "Peak reserved GPU memory (GiB)", 1),
    )):
        seed_points(ax, terminal, metric, scale)
        ax.set_xlabel(label)
    finish_figure(fig, output, "resource_comparison", seed_note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, action="append",
                        help="Kaggle output root; repeat to scan several downloaded roots")
    parser.add_argument("--final", action="store_true",
                        help="Require all 15 runs and verify their archived Kaggle evidence")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    roots = args.input_root or [default_input_root()]
    output = args.output_dir or ROOT / "results" / ("phase2_final_validation" if args.final else "phase2_preview")
    if output.resolve() == (ROOT / "results" / "phase2_preliminary").resolve():
        raise ValueError("The original preliminary analysis is archived; choose a different output directory")
    runs, coverage = discover(roots, require_all=args.final)
    covered = [seed for seed in SEEDS if coverage[str(seed)]["cohort_included"]]
    manifest = None
    if args.final:
        manifest = verify_evidence(runs, load_json(ROOT / "experiments" / "phase2.json"),
                                   load_json(ROOT / "results" / "phase1" / "config.json"),
                                   load_json(ROOT / "results" / "phase2_preliminary" / "summary.json"))
    rows = []
    summaries = []
    for key in sorted(runs, key=lambda item: (item[0], list(VARIANTS).index(item[1]))):
        record = runs[key]
        run_rows = per_epoch_rows(record)
        rows.extend(run_rows)
        summaries.append(run_summary(record, run_rows))
    if not rows:
        raise ValueError("No complete official Phase 2 cohorts were found")
    terminal = terminal_rows(summaries)
    paired = paired_comparison(terminal)
    stats = aggregate(terminal, paired)
    selected = [row for row in rows if row["epoch"] in SELECTED_EPOCHS]
    diagnostics = [row for row in rows if row["variant"] in ADAPTIVE]
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_epoch", rows), ("selected_epochs", selected), ("controller_diagnostics", diagnostics),
                       ("controller_by_run", [{"seed": r["seed"], "variant": r["variant"], **r["controller"]}
                                              for r in summaries if r["controller"] is not None]),
                       ("terminal_metrics", terminal), ("paired_primary", paired)):
        write_csv(output / f"{name}.csv", data)
    if manifest is not None:
        save_json(output / "evidence_manifest.json", manifest)
    provenance = runs[(417, "ntp")]["metrics"]["provenance"]
    report = {
        "status": "final_validation_awaiting_review" if args.final else "preliminary",
        "test_split_accessed": False,
        "source_commit": PLAN_COMMIT,
        "protocol": {"seeds": list(SEEDS), "variants": list(VARIANTS), "epochs": 30,
                     "batch_size": 32, "sequence_length": 128, "precision": "fp16",
                     "gpu": "Tesla T4", "validation_targets": 245511},
        "software": provenance,
        "cohort_coverage": coverage,
        "cohorts_included": covered,
        "runs": summaries,
        "per_epoch": rows,
        "terminal_metrics": terminal,
        "paired_primary": paired,
        "aggregate": stats,
        "interpretation_limits": [
            "Results are descriptive across the included seeds.",
            "Possible overfitting is flagged from falling update-mean training primary loss and rising validation loss; it is not a causal diagnosis.",
            "Training primary loss is an unweighted mean of per-update batch means.",
            "Controller norm ratio is primary hidden-gradient norm divided by 0.5 times auxiliary hidden-gradient norm.",
            "Timing and peak memory are reported by the official run artifacts; epoch timing excludes validation and checkpoint writes.",
        ],
    }
    save_json(output / "summary.json", report)
    render_figures(rows, terminal, paired, len(covered), output)
    print(f"Included complete seed cohorts: {report['cohorts_included']}")
    print(f"Wrote analysis artifacts to {output}")
    print(f"Runs analyzed: {len(summaries)}")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f"analysis failed: {exc}", file=sys.stderr)
        raise SystemExit(2)

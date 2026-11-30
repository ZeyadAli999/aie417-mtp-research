"""Publish compact Phase 1 metrics and figures from completed local runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

COLORS = ("#1464a5", "#b54a19")
VARIANTS = ("ntp", "mtp")
LABELS = ("NTP", "MTP")
SUMMARY_FIELDS = (
    "config", "provenance", "initial_backbone_sha256", "prepared_sha256",
    "trainable_parameters", "additional_parameters", "optimizer_updates", "tokens_processed",
    "initial_validation", "validation", "training_seconds", "elapsed_wall_seconds",
    "logging_seconds_within_training", "recovery_checkpoint_seconds", "final_checkpoint_seconds",
    "initial_validation_seconds", "final_validation_seconds", "peak_cuda_allocated_bytes",
    "peak_cuda_reserved_bytes", "resume_segments",
)


def load_complete(root):
    records = [json.loads((root / variant / "metrics.json").read_text(encoding="utf-8"))
               for variant in VARIANTS]
    ntp, mtp = records
    frozen = ntp["frozen_experiment"]
    expected = frozen["expected"]
    for candidate, variant in zip(records, VARIANTS):
        journal = root / variant / "events.jsonl"
        events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
        if events[-1]["event"] != "completed":
            raise ValueError(f"{variant} did not report completion")
        if (candidate["frozen_experiment"] != frozen or candidate["config"]["variant"] != variant or
                candidate["optimizer_updates"] != frozen["training"]["updates"] or
                candidate["tokens_processed"] != expected["train_tokens"] or
                candidate["validation"]["valid_targets"] != expected["validation_targets"] or
                candidate["initial_validation"]["valid_targets"] != expected["validation_targets"]):
            raise ValueError(f"{variant} did not match the frozen protocol")
        candidate["failures"] = [{"utc": event["utc"], "error_type": event["error_type"]}
                                 for event in events if event["event"] == "failed"]
    for key in ("provenance", "prepared_sha256", "initial_backbone_sha256", "initial_validation"):
        if ntp[key] != mtp[key]:
            raise ValueError(f"Comparison mismatch: {key}")
    if [(entry["update"], entry["tokens_processed"]) for entry in ntp["history"]] != [
        (entry["update"], entry["tokens_processed"]) for entry in mtp["history"]
    ]:
        raise ValueError("The per-update token budgets do not match")
    return frozen, records


def save(fig, output, title, name):
    fig.suptitle(title, x=0.05, ha="left", fontweight="bold", fontsize=13)
    fig.savefig(output / name, dpi=320, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def bars(ax, values, title, ylabel, formatter=None, labels=None, colors=COLORS):
    if labels is None:
        labels = LABELS
    artists = ax.bar(labels, values, color=colors, width=0.58)
    ax.bar_label(artists, fmt=formatter or "%.2f", padding=3, fontsize=9)
    ax.set_ylim(0, 1.22 * max(values))
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)


def figures(records, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#dce3eb",
        "axes.labelcolor": "#283546", "xtick.color": "#283546", "ytick.color": "#283546",
    })
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.7), sharex=True, sharey=True, layout="constrained")
    for ax, result, label, color in zip(axes, records, LABELS, COLORS):
        trace = result["history"]
        ax.plot([row["update"] for row in trace], [row["head1_loss"] for row in trace],
                color=color, linewidth=0.55, alpha=0.55)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_ylabel("Cross-entropy")
    axes[-1].set_xlabel("Optimizer update")
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    save(fig, output, "Training loss · Head 1 at every update", "head1-training.png")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
    prefixes = ("Start", *LABELS)
    palette = ("#75879b", *COLORS)
    baseline = records[0]["initial_validation"]
    validation = [item["validation"] for item in records]
    bars(axes[0], [row["perplexity"] for row in (baseline, *validation)], "Perplexity",
         "Perplexity", labels=prefixes, colors=palette)
    bars(axes[1], [row["top1_accuracy"] * 100 for row in (baseline, *validation)], "Top-1 accuracy",
         "Correct tokens (%)", "%.2f%%", labels=prefixes, colors=palette)
    axes[1].yaxis.set_major_formatter(PercentFormatter(100))
    save(fig, output, "Full validation · 245,511 Head 1 targets", "validation.png")

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.4), layout="constrained")
    bars(axes[0], [item["training_seconds"] / 60 for item in records], "Optimizer loop", "Minutes")
    for ax, key, title in zip(axes[1:], ("allocated", "reserved"), ("Peak allocation", "Peak reservation")):
        bars(ax, [item[f"peak_cuda_{key}_bytes"] / 2**20 for item in records], title, "MiB", "%.0f")
    save(fig, output, "Training time and CUDA memory", "runtime-memory.png")

    fig, ax = plt.subplots(figsize=(4.6, 3.3), layout="constrained")
    bars(ax, [item["trainable_parameters"] / 1e6 for item in records], "Trainable parameters", "Millions")
    save(fig, output, "Model size · MTP adds 589,824 parameters", "parameters.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/phase1-controlled"))
    parser.add_argument("--output", type=Path, default=Path("results/phase1"))
    args = parser.parse_args()
    frozen, records = load_complete(args.runs)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"experiment": frozen["experiment"], "variants": {}}
    for variant, item in zip(VARIANTS, records):
        summary["variants"][variant] = {key: item[key] for key in (*SUMMARY_FIELDS, "failures")}
        for key in ("head1_loss", "head2_loss"):
            values = [row[key] for row in item["history"] if row[key] is not None]
            if values:
                summary["variants"][variant][f"training_{key}"] = {
                    "first": values[0], "last": values[-1], "mean_over_updates": sum(values) / len(values)
                }
    for name, contents in (("metrics.json", summary), ("config.json", frozen)):
        (args.output / name).write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    figures(records, args.output)


if __name__ == "__main__":
    main()

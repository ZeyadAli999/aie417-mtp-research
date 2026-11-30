"""Archive controlled Phase 1 traces and render figures from the public evidence."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

COLORS = ("#1464a5", "#b54a19")
VARIANTS = ("ntp", "mtp")
LABELS = ("NTP", "MTP")
TRACE_FIELDS = ("update", "tokens_processed", "head1_loss", "head2_loss", "loss")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata_digest(path):
    # Normalize line endings so Git checkouts on Windows and Linux agree.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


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
    import matplotlib.pyplot as plt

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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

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


def archive_traces(directory, runs):
    frozen, raw = load_complete(runs)
    if frozen != read_json(directory / "config.json"):
        raise ValueError("The run configuration differs from the published configuration")
    published = read_json(directory / "metrics.json")["variants"]
    manifest = {
        "schema_version": 1,
        "columns": list(TRACE_FIELDS),
        "metadata": {name: metadata_digest(directory / name) for name in ("config.json", "metrics.json")},
        "traces": {},
    }
    for variant, record in zip(VARIANTS, raw):
        for key in ("config", "provenance", "prepared_sha256", "initial_backbone_sha256", "validation"):
            if record[key] != published[variant][key]:
                raise ValueError(f"{variant} raw {key} differs from the published metrics")
        csv_stream = io.StringIO(newline="")
        writer = csv.DictWriter(csv_stream, TRACE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in TRACE_FIELDS} for row in record["history"])
        name = f"{variant}-updates.csv.gz"
        (directory / name).write_bytes(gzip.compress(csv_stream.getvalue().encode("utf-8"), mtime=0))
        manifest["traces"][variant] = {
            "file": name, "sha256": file_digest(directory / name), "rows": len(record["history"]),
        }
    (directory / "traces.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_archive(directory):
    manifest = read_json(directory / "traces.json")
    if manifest["schema_version"] != 1 or manifest["columns"] != list(TRACE_FIELDS):
        raise ValueError("Unsupported trace schema")
    for name in ("config.json", "metrics.json"):
        if metadata_digest(directory / name) != manifest["metadata"][name]:
            raise ValueError(f"Published metadata checksum mismatch: {name}")
    frozen = read_json(directory / "config.json")
    summary = read_json(directory / "metrics.json")["variants"]
    records = []
    for variant in VARIANTS:
        trace = manifest["traces"][variant]
        path = directory / f"{variant}-updates.csv.gz"
        if path.name != trace["file"] or file_digest(path) != trace["sha256"]:
            raise ValueError(f"{variant} trace checksum mismatch")
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(TRACE_FIELDS):
                raise ValueError(f"{variant} trace columns differ from the manifest")
            rows = [{
                "update": int(row["update"]), "tokens_processed": int(row["tokens_processed"]),
                "head1_loss": float(row["head1_loss"]),
                "head2_loss": float(row["head2_loss"]) if row["head2_loss"] else None,
                "loss": float(row["loss"]),
            } for row in reader]

        record = summary[variant]
        expected_updates = frozen["training"]["updates"]
        if (len(rows) != trace["rows"] or len(rows) != expected_updates or
                [row["update"] for row in rows] != list(range(1, expected_updates + 1)) or
                rows[-1]["tokens_processed"] != frozen["expected"]["train_tokens"]):
            raise ValueError(f"{variant} update or token budget differs from the frozen run")
        for key in ("head1_loss", "head2_loss"):
            values = [row[key] for row in rows if row[key] is not None]
            expected = record.get(f"training_{key}")
            if expected is None and not values:
                continue
            if len(values) != expected_updates or not expected:
                raise ValueError(f"{variant} has missing or unexpected {key} values")
            # fsum avoids interpreter-specific rounding in long float sums.
            if (values[0] != expected["first"] or values[-1] != expected["last"] or
                    not math.isclose(math.fsum(values) / len(values), expected["mean_over_updates"], rel_tol=1e-12)):
                raise ValueError(f"{variant} {key} differs from the published summary")
        for row in rows:
            combined = row["head1_loss"] + frozen["training"]["lambda_aux"] * (row["head2_loss"] or 0.0)
            if not math.isclose(row["loss"], combined, rel_tol=2e-7):
                raise ValueError(f"{variant} objective mismatch at update {row['update']}")
        records.append({**record, "history": rows})
    budgets = [[row["tokens_processed"] for row in item["history"]] for item in records]
    if budgets[0] != budgets[1] or any(right <= left for left, right in zip([0] + budgets[0], budgets[0])):
        raise ValueError("Per-update token budgets differ or fail to increase")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/phase1"))
    parser.add_argument("--runs", type=Path, help="Export traces from the original local run files")
    parser.add_argument("--output", type=Path, help="Figure directory, defaulting to the archive")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.runs:
        archive_traces(args.archive, args.runs)
    records = load_archive(args.archive)
    print(f"Verified {len(records[0]['history']):,} archived updates per variant")
    if not args.verify_only:
        output = args.output or args.archive
        output.mkdir(parents=True, exist_ok=True)
        figures(records, output)


if __name__ == "__main__":
    main()

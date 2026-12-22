"""Audit retained metrics, then build the publication figures and dashboard dataset."""
import csv
import hashlib
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "results/review"
V = ROOT / "results/phase2_final_validation"
P = ROOT / "paper/final"
F = P / "figures"
VARIANTS = ("ntp", "mtp", "ga_mtp", "alignment_only", "magnitude_cap_only")
DEV = ("standard_mtp", "ga_mtp_v1", "calibrated_ga_mtp_v2")
NAMES = dict(zip(VARIANTS, ("Base NTP", "Standard MTP", "GA-MTP V1", "Alignment only", "Cap only")))
NAMES.update(zip(DEV, ("Standard MTP", "GA-MTP V1", "Calibrated V2")))
NAMES["base_ntp"] = NAMES["ntp"]
COLORS = dict(zip(VARIANTS, ("#585d67", "#245c68", "#96422e", "#735779", "#6c7036")))
COLORS.update(zip(DEV, (COLORS["mtp"], COLORS["ga_mtp"], "#35694b")))
STYLES = dict(zip(VARIANTS, ("-", "-", "-", "--", ":")))
SEEDS = (417, 418, 419)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def number(value):
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Numerical mismatch: {a} vs {b}")


def verify_metrics(row, prefix=""):
    close(row["perplexity"], math.exp(row["cross_entropy"]))
    close(row["top1_accuracy"], row[prefix + "correct"] / row[prefix + ("targets" if prefix else "valid_targets")])


def assemble():
    manifest = read(E / "source-manifest.json")
    for item in manifest:
        path = ROOT / item["archive"]
        with path.open("rb") as stream:
            assert path.stat().st_size == item["bytes"]
            assert hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]
    terminal = rows(V / "terminal_metrics.csv")
    epochs = rows(V / "per_epoch.csv")
    controllers = rows(V / "controller_by_run.csv")
    held = read(E / "held-out/held_out_report.json")["rows"]
    test = {(r["seed"], r["variant"]): r for r in held}
    assert len(terminal) == len(test) == len(held) == 15 and len(epochs) == 450
    assert set(test) == {(s, v) for s in SEEDS for v in VARIANTS}
    runs = []
    for row in terminal:
        seed, variant = row["seed"], row["variant"]
        ts = [r for r in epochs if (r["seed"], r["variant"]) == (seed, variant)]
        assert [r["epoch"] for r in ts] == list(range(1, 31))
        assert ts[-1]["optimizer_updates"] == 17850 and ts[-1]["tokens_processed"] == 71811120
        assert min(ts, key=lambda r: r["perplexity"])["epoch"] == row["best_epoch"]
        for r in ts:
            assert r["validation_targets"] == 245511
            verify_metrics(r, "validation_")
        for metric in ("cross_entropy", "perplexity", "top1_accuracy"):
            close(row[metric], ts[-1][metric])
        receipt = test[seed, variant]
        name = f"{seed}-{variant}"
        assert receipt == read(E / f"held-out/{name}.receipt.json")
        assert receipt["metrics"] == read(E / f"held-out/{name}.metrics.json")
        val = receipt["metrics"]
        assert val["valid_targets"] == 281242 and val["split"] == "test"
        assert receipt["epoch"] == 30 and receipt["optimizer_updates"] == 17850
        verify_metrics(val)
        runs.append(dict(cohort="P2-005", seed=seed, variant=variant, epoch=30, validation=row,
                         test=val, sha256=receipt["sha256"], identity=receipt["official_run_id"],
                         source=f"results/review/held-out/{name}.receipt.json"))
    caps = [r for r in controllers if r["magnitude_cap_activation_denominator"]]
    assert len(caps) == 6 and all(r["magnitude_cap_activation_count"] == 0 and
                                 r["magnitude_cap_activation_denominator"] == 17850 for r in caps)
    development = {}
    for cohort, seed, epoch, source in (
        ("P2-007B", 501, 3, "pilot/validation_trajectories.csv"),
        ("P2-007D", 502, 30, "long/validation_trajectories.csv"),
        ("P2-010", 502, 8, "overnight/validation_training_dynamics.csv"),
    ):
        development[cohort] = rows(E / source)
        for val in development[cohort]:
            verify_metrics(val)
            if val["epoch"] == epoch:
                runs.append(dict(cohort=cohort, seed=seed, variant=val["arm"], epoch=epoch,
                                 validation=val, source=f"results/review/{source}"))
    clipping = rows(E / "clipping/validation_endpoints.csv")
    for row in clipping:
        if row["run_id"].startswith("archived"):
            continue
        source = f'clipping/{row["run_id"]}/epochs.json'
        ts = read(E / source)
        assert ts[-1]["epoch"] == 8
        val = ts[-1]["validation"]
        verify_metrics(val)
        for k, c in (("cross_entropy", "terminal_ce"), ("perplexity", "terminal_perplexity"),
                     ("top1_accuracy", "terminal_accuracy")):
            close(val[k], row[c])
        runs.append(dict(cohort="P2-011B", seed=row["seed"], variant=row["arm"], epoch=8,
                         validation=val, clip=row["max_grad_norm"], sha256=row["terminal_sha256"],
                         source=f"results/review/{source}"))
    assert Counter(r["cohort"] for r in runs) == {"P2-005": 15, "P2-007B": 3, "P2-007D": 3, "P2-010": 4, "P2-011B": 6}
    assert len({(r["cohort"], r["seed"], r["variant"], r.get("clip")) for r in runs}) == 31

    benchmark = read(E / "cache/benchmark.json")
    assert benchmark["design"]["precision"] == "fp32" and benchmark["design"]["tf32"] is False
    cases, exact = [], 0
    for case in benchmark["cases"]:
        timed = [pair["modes"] for pair in case["pairs"] if not pair["warmup"]]
        assert len(timed) == 6 and len(case["pairs"]) == 8
        for pair in case["pairs"]:
            a, b = (pair["modes"][mode]["token_ids"] for mode in ("cached", "uncached"))
            assert a == b and len(a) == case["new_tokens"]
            exact += 1
        speed = st.median(p["uncached"]["end_to_end_wall_ms"] / p["cached"]["end_to_end_wall_ms"] for p in timed)
        close(speed, case["paired_end_to_end_speedup"]["median"])
        item = {k: case[k] for k in ("family", "prompt", "prompt_tokens", "new_tokens")}
        item["speedup"] = speed
        item["modes"] = {}
        for mode in ("cached", "uncached"):
            item["modes"][mode] = {k: st.median(p[mode][k] for p in timed) for k in case["summary"][mode]}
            for k, v in item["modes"][mode].items():
                close(v, case["summary"][mode][k]["median"])
        cases.append(item)
    primary = [r for r in cases if r["family"] == "primary"]
    assert len(cases) == 41 and len(primary) == 32 and exact == 328
    median = st.median(r["speedup"] for r in primary)
    close(median, benchmark["primary_speedup"]["median"])
    by_length = benchmark["primary_by_context_length"]
    for n, entry in by_length.items():
        group = [r for r in primary if r["prompt_tokens"] == int(n)]
        close(st.median(r["speedup"] for r in group), entry["paired_speedup_across_workloads"]["median"])
        for mode, fields in entry["modes"].items():
            for k, v in fields.items():
                close(st.median(r["modes"][mode][k] for r in group), v["median"])
    print(f"Verified {len(manifest)} source files, 31 runs, 450 validation epochs, 15 test receipts and {exact} cache pairs.")
    return dict(runs=runs, epochs=epochs, controllers=controllers, development=development, clipping=clipping,
                clipping_audit=read(E / "clipping-audit/independent_acceptance.json"),
                phase1=read(ROOT / "results/phase1/metrics.json")["variants"],
                pilot=read(E / "pilot/decision.json"),
                long=rows(E / "long/terminal_and_descriptive_best.csv"),
                cache=dict(cases=cases, median=median, exact_pairs=exact, by_length=by_length),
                fp16=read(E / "overnight/benchmark_audit.json"),
                archived_demo=read(E / "cpu/project_checkpoint_demo.json"), names=NAMES)


def save(fig, name):
    fig.savefig(F / (name + ".svg"), metadata={"Date": None})
    fig.savefig(F / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def diagram(name, boxes, arrows, annotations):
    fig, ax = plt.subplots(figsize=(3.45, 1.55), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 5))
    ax.axis("off")
    for x, y, label in boxes:
        ax.text(x, y, label, ha="center", va="center",
                bbox={"boxstyle": "square,pad=.3", "fc": "white", "ec": "#333333", "lw": .7})
    for x, y, tx, ty in arrows:
        ax.annotate("", xy=(tx, ty), xytext=(x, y), arrowprops={"arrowstyle": "->", "lw": .8})
    for x, y, label in annotations:
        ax.text(x, y, label, ha="center", color=COLORS["mtp"])
    save(fig, name)


def plots(data):
    diagram("architecture",
            [(1.65, 2.5, "Causal trunk\n" + r"$h_t=f_\theta(x_{\leq t})$"), (5.2, 3.65, r"$Wh_t$"),
             (5.2, 1.3, r"$WAh_t$"), (8.45, 3.65, r"$x_{t+1},\,L_1$"), (8.45, 1.3, r"$x_{t+2},\,L_2$")],
            [(3.1, 2.75, 4.5, 3.55), (3.1, 2.3, 4.35, 1.45), (6, 3.65, 7.4, 3.65), (6.1, 1.3, 7.4, 1.3)],
            [(5.2, 4.58, "All variants"), (5.2, .38, "MTP variants")])
    diagram("gradient-flow",
            [(1.3, 3.45, r"$L_1,\,L_2$"), (4.9, 3.45, r"$g_i=\partial L_i/\partial h$"), (8.55, 3.45, r"$c,\,M$"),
             (8.55, 1.35, r"$\mathrm{sg}(\lambda)$"), (4.1, 1.35, r"$L_1+\mathrm{sg}(\lambda)L_2$")],
            [(2.2, 3.45, 3.5, 3.45), (6.3, 3.45, 7.82, 3.45), (8.55, 2.94, 8.55, 1.88), (7.55, 1.35, 5.9, 1.35)],
            [(4.9, 4.4, "Detached FP32 probes"), (4.1, .33, "Backward, unscale, clip, AdamW")])

    fig, ax = plt.subplots(figsize=(3.46, 2.34), layout="constrained")
    for variant in reversed(VARIANTS):
        group = [r for r in data["epochs"] if r["variant"] == variant]
        points = [[r["perplexity"] for r in group if r["epoch"] == ep] for ep in range(1, 31)]
        means, sd = [st.mean(p) for p in points], [st.stdev(p) for p in points]
        ax.plot(range(1, 31), means, STYLES[variant], color=COLORS[variant], label=NAMES[variant])
        ax.fill_between(range(1, 31), [m-s for m,s in zip(means,sd)], [m+s for m,s in zip(means,sd)],
                        color=COLORS[variant], alpha=.12, linewidth=0)
    ax.set(xlabel="Epoch", ylabel="Head 1 validation perplexity")
    ax.legend(loc="upper left", ncol=2)
    save(fig, "validation-trajectories")

    official = [r for r in data["runs"] if "test" in r]
    fig, axes = plt.subplots(1, 2, figsize=(7.04, 2.1), sharey=True, layout="constrained")
    for split, ax in zip(("validation", "test"), axes):
        for i, v in enumerate(VARIANTS):
            points = {r["seed"]: r[split]["perplexity"] for r in official if r["variant"] == v}
            ax.plot([min(points.values()), max(points.values())], [i, i], color=COLORS[v], alpha=.5)
            for seed, symbol, offset in zip(SEEDS, ("o", "s", "^"), (-.19, 0, .19)):
                ax.scatter(points[seed], i + offset, marker=symbol, facecolor="white", edgecolor=COLORS[v], s=20,
                           zorder=3, label=str(seed) if i == 0 else None)
        ax.set(yticks=range(5), yticklabels=[NAMES[v] for v in VARIANTS], xlabel=f"{split.capitalize()} perplexity", xlim=(48, 152))
        ax.xaxis.grid(True, color="#dddddd", linewidth=.5)
    axes[0].set_ylim(4.5, -.5)
    axes[1].legend(loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.22))
    save(fig, "matched-endpoints")

    fig, axes = plt.subplots(1, 2, figsize=(7.04, 2.04), layout="constrained")
    for v in VARIANTS[2:]:
        group = [r for r in data["epochs"] if r["variant"] == v]
        for ax, key in zip(axes, ("dynamic_lambda_mean", "gradient_cosine_mean")):
            ax.plot(range(1, 31), [st.mean(r[key] for r in group if r["epoch"] == ep) for ep in range(1, 31)],
                    STYLES[v], color=COLORS[v], label=NAMES[v])
    axes[0].axhline(.5, c=COLORS["mtp"], lw=1, ls="--", label="Standard fixed weight")
    axes[0].set(xlabel="Epoch", ylabel=r"Mean auxiliary weight $\lambda$", ylim=(0, .56))
    axes[1].set(xlabel="Epoch", ylabel="Mean hidden-gradient cosine")
    axes[0].legend(loc="center right")
    save(fig, "controller")

    fig, axes = plt.subplots(1, 2, figsize=(7.04, 2.12), sharey=True, layout="constrained")
    for ax, cohort, title in zip(axes, ("P2-007B", "P2-007D"), ("seed 501 pilot", "seed 502 long horizon")):
        for v in DEV:
            pts = [r for r in data["development"][cohort] if r["arm"] == v and r["epoch"] > 0]
            ax.plot([r["epoch"] for r in pts], [r["perplexity"] for r in pts],
                    "-o" if cohort == "P2-007B" else "-", markersize=2, color=COLORS[v], label=NAMES[v])
        ax.set_xlabel(f"Epoch ({title})")
    axes[0].set(ylabel="Validation perplexity", xticks=[1, 2, 3])
    axes[1].legend(loc="upper left")
    save(fig, "calibration")

    fig, axes = plt.subplots(1, 2, figsize=(7.04, 2.12), layout="constrained")
    lengths = [32, 128, 256, 512]
    stats = data["cache"]["by_length"]
    for mode, style, color in (("uncached", "s--", "#333333"), ("cached", "o-", COLORS["mtp"])):
        axes[0].plot(lengths, [stats[str(n)]["modes"][mode]["end_to_end_wall_ms"]["median"] for n in lengths],
                     style, color=color, label=mode.capitalize(), markersize=4)
    axes[0].set(ylabel="Median wall latency (ms)")
    axes[0].legend()
    s = [stats[str(n)]["paired_speedup_across_workloads"] for n in lengths]
    axes[1].plot(lengths, [r["median"] for r in s], "o-", color=COLORS["mtp"], markersize=4)
    axes[1].vlines(lengths, [r["min"] for r in s], [r["max"] for r in s], color=COLORS["mtp"], alpha=.6)
    axes[1].axhline(1, linestyle=":", color="#555555")
    axes[1].set(ylabel="Paired speedup (×)", ylim=(0, 7))
    for ax in axes:
        ax.set(xlabel="Prompt length (tokens)", xticks=lengths)
    save(fig, "kv-cache")


def latex(data):
    runs = [r for r in data["runs"] if "test" in r]
    table, paired, cache = [], [], []
    for variant in VARIANTS:
        group = [r for r in runs if r["variant"] == variant]
        cols = [NAMES[variant]]
        for split, key, scale, digits in [
            (s, k, a, d) for s in ("validation", "test")
            for k, a, d in (("cross_entropy", 1, 3), ("perplexity", 1, 2), ("top1_accuracy", 100, 2))
        ] + [("validation", "training_seconds", 1/60, 1), ("validation", "peak_allocated_gib", 1, 2)]:
            values = [r[split][key] * scale for r in group]
            cols.append("$" + f"{st.mean(values):.{digits}f}" + r"\pm" + f"{st.stdev(values):.{digits}f}" + "$")
        table.append(" & ".join(cols) + r" \\")
    for seed in SEEDS:
        a, b = [next(r for r in runs if r["variant"] == v and r["seed"] == seed) for v in ("mtp", "ga_mtp")]
        vals = [str(seed)]
        for split in ("validation", "test"):
            x, y = a[split]["perplexity"], b[split]["perplexity"]
            vals += [f"{x:.3f}", f"{y:.3f}", f"{y-x:+.3f}"]
        paired.append(" & ".join(vals) + r" \\")
    for n, row in data["cache"]["by_length"].items():
        vals = [n]
        for key, scale in (("end_to_end_wall_ms", 1), ("tokens_per_second", 1), ("peak_allocated_bytes", 2**20)):
            vals += [f'{row["modes"][mode][key]["median"]/scale:.1f}' for mode in ("uncached", "cached")]
        vals += [f'{row["paired_speedup_across_workloads"]["median"]:.3f}']
        cache.append(" & ".join(vals) + r" \\")
    for name, lines in (("official", table), ("pair", paired), ("cache", cache)):
        (P / f"{name}-rows.tex").write_text("\n".join(lines + [r"\bottomrule"]) + "\n", encoding="utf-8")


def unified_figures(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.04, 2.05), layout="constrained")
    epochs = range(1, 31)
    for variant in VARIANTS[:3]:
        for ax, metric in zip(axes, ("training_primary_ce_mean", "perplexity")):
            points = [[r[metric] for r in data["epochs"] if r["variant"] == variant and r["epoch"] == epoch]
                      for epoch in epochs]
            means = [st.mean(group) for group in points]
            spread = [st.stdev(group) for group in points]
            color = COLORS[variant]
            ax.plot(epochs, means, color=color, label=NAMES[variant])
            ax.fill_between(epochs, [m-s for m, s in zip(means, spread)],
                            [m+s for m, s in zip(means, spread)], color=color, alpha=.15, linewidth=0)
            ax.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20, 25, 30])
    axes[0].set_ylabel("Training Head 1 CE (nats)")
    axes[1].set_ylabel("Full-validation Head 1 PPL")
    axes[1].legend(loc="upper left")
    save(fig, "training-dynamics")

    fig, ax = plt.subplots(figsize=(3.46, 2.12), layout="constrained")
    cosines = [r["gradient_cosine_mean"] for r in data["controllers"] if r["variant"] == "ga_mtp"]
    ax.axvspan(min(cosines), max(cosines), color="#a6895e", alpha=.35)
    ax.axvline(.05, color="#6f7868", linestyle=":", linewidth=.8)
    ax.plot([-.01, .09], [.5, .5], "--", color=COLORS["mtp"], label="Standard MTP")
    ax.plot([-.01, 0, .09], [0, 0, .045], color=COLORS["ga_mtp"], label="V1")
    ax.plot([-.01, 0, .05, .09], [0, 0, .5, .5], color=COLORS[DEV[2]], label="V2")
    ax.set(xlabel="Hidden-gradient cosine, c", ylabel="Auxiliary coefficient",
           xlim=(-.01, .09), ylim=(-.02, .56), xticks=[0, .025, .05, .075])
    ax.legend(loc="center right")
    save(fig, "gate-response")


def main():
    F.mkdir(parents=True, exist_ok=True)
    (ROOT / "dashboard").mkdir(exist_ok=True)
    data = assemble()
    (ROOT / "dashboard/data.json").write_text(json.dumps(data, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": .65, "legend.frameon": False,
                         "legend.fontsize": 7, "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "aie417-p2-012"})
    plots(data)
    unified_figures(data)
    latex(data)


if __name__ == "__main__":
    main()

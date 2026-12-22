import csv
import json
import math

import pytest

from tools import analyze_phase2 as analysis


def test_export_keeps_diagnostics_when_first_row_is_baseline(tmp_path):
    updates = [
        {"gradient_cosine": 0.2, "dynamic_lambda": 0.1, "magnitude_ratio": 0.75,
         "magnitude_cap_binds": True, "zero_weight_reason": None},
        {"gradient_cosine": None, "dynamic_lambda": 0, "magnitude_cap_binds": None,
         "zero_weight_reason": "zero_norm"},
    ]
    diagnostics = analysis.controller_summary(updates, "ga_mtp")
    path = tmp_path / "diagnostics.csv"
    analysis.write_csv(path, [{"variant": "ntp"}, {"variant": "ga_mtp", **diagnostics}])
    with path.open(encoding="utf-8") as stream:
        baseline, adaptive = list(csv.DictReader(stream))
    assert baseline["gradient_cosine_mean"] == baseline["magnitude_cap_activation_count"] == ""
    assert float(adaptive["gradient_cosine_mean"]) == 0.2
    assert adaptive["updates_with_defined_cosine"] == adaptive["updates_with_undefined_cosine"] == "1"
    assert float(adaptive["positive_alignment_fraction"]) == 1
    assert float(adaptive["zero_lambda_fraction"]) == 0.5
    assert adaptive["magnitude_cap_activation_count"] == adaptive["magnitude_cap_activation_denominator"] == "1"
    assert json.loads(adaptive["zero_weight_reasons"]) == {"zero_norm": 1}


def test_missing_diagnostics_remain_missing():
    assert analysis.controller_summary([{}], "mtp") is None
    empty = analysis.controller_summary([{}], "ga_mtp")
    assert empty["gradient_cosine_mean"] is None
    assert empty["updates_with_undefined_cosine"] is None
    assert empty["zero_lambda_fraction"] is None
    assert empty["zero_weight_reasons"] is None
    alignment = analysis.controller_summary([
        {"gradient_cosine": 0.0, "dynamic_lambda": 0, "magnitude_cap_binds": None}
    ], "alignment_only")
    assert alignment["positive_alignment_fraction"] == 0
    assert alignment["magnitude_cap_activation_count"] is None
    assert alignment["magnitude_cap_activation_denominator"] is None


def test_final_cohort_rejects_incomplete_and_duplicate_runs(tmp_path, monkeypatch):
    def load(path):
        seed, variant = path.parent.name.split("-", 1)
        return {"seed": int(seed), "variant": variant, "complete": True, "sha256": "same"}

    monkeypatch.setattr(analysis, "verify_and_load", load)
    missing = tmp_path / "419-ga_mtp" / "metrics.json"
    for seed in analysis.SEEDS:
        for variant in analysis.VARIANTS:
            path = tmp_path / f"{seed}-{variant}" / "metrics.json"
            if path != missing:
                path.parent.mkdir()
                path.touch()
    found, _ = analysis.discover([tmp_path])
    assert len(found) == 10
    with pytest.raises(ValueError, match="419.*ga_mtp"):
        analysis.discover([tmp_path], require_all=True)
    missing.parent.mkdir()
    missing.touch()
    assert len(analysis.discover([tmp_path], require_all=True)[0]) == 15
    duplicate = tmp_path / "duplicate" / "419-ga_mtp" / "metrics.json"
    duplicate.parent.mkdir(parents=True)
    duplicate.touch()
    with pytest.raises(ValueError, match="Duplicate.*419.*ga_mtp"):
        analysis.discover([tmp_path], require_all=True)


def test_paired_sample_statistics_and_perplexity_aggregation():
    rows = []
    for i, seed in enumerate(analysis.SEEDS, 1):
        for variant in analysis.VARIANTS:
            ppl = 10 * i + 2 * i * (variant == "ga_mtp")
            rows.append({"seed": seed, "variant": variant, "perplexity": ppl,
                         "cross_entropy": math.log(ppl), "top1_accuracy": 0.5,
                         **dict.fromkeys(("best_perplexity", "terminal_minus_best_perplexity",
                                          "training_seconds", "elapsed_seconds", "peak_allocated_gib",
                                          "peak_reserved_gib", "trainable_parameters", "additional_parameters"), 1)})
    paired = analysis.paired_comparison(rows)
    assert [r["ga_minus_standard"] for r in paired] == [2, 4, 6]
    result = analysis.aggregate(rows, paired)
    assert result["paired_primary"]["ga_minus_standard"] == {"n": 3, "mean": 4, "sample_sd": 2}
    assert result["paired_primary"]["relative_difference_pct"]["mean"] == 20
    standard = result["by_variant"]["mtp"]
    assert standard["perplexity"]["mean"] == 20
    assert standard["exp_mean_cross_entropy"] == pytest.approx((10 * 20 * 30) ** (1 / 3))


def test_trajectory_uses_seed_mean_and_sample_sd(tmp_path):
    rows = [{"epoch": 1, "variant": "mtp", "perplexity": x} for x in (10, 20, 30)]
    rows.append({"epoch": 1, "variant": "ntp", "perplexity": 100})
    fig, ax = analysis.plt.subplots()
    analysis.trajectory(ax, rows, "mtp", "perplexity", "Standard MTP")
    assert ax.lines[0].get_ydata()[0] == 20
    assert math.isnan(ax.lines[0].get_ydata()[1])
    vertices = ax.collections[0].get_paths()[0].vertices
    assert set(vertices[:, 1]) == {10, 30}
    analysis.finish_figure(fig, tmp_path, "trajectory", "n = 3")
    assert (tmp_path / "trajectory.pdf").read_bytes().startswith(b"%PDF")

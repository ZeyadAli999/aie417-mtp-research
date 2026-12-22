"""Specific acceptance and checkpoint-retention regressions for P2-011B."""
import pytest

from mtp.recovery import sha256_file
from tools.clip_review import acceptance, check_receipt


def paired(seed, ce, accuracy, stable=True):
    return {"seed": seed, "clip5_minus_clip1": {"cross_entropy": ce, "top1_accuracy": accuracy},
            "zero_nonfinite_and_skipped": stable}


def test_ntp_acceptance_requires_both_seeds_and_each_registered_gate():
    first = paired(502, -.02, .0021)
    assert acceptance([first])["status"] == "incomplete"
    assert acceptance([first, paired(503, -.025, .0021)])["status"] == "passed"
    assert acceptance([first, paired(503, .001, .020)])["status"] == "did_not_pass"
    assert acceptance([first, paired(503, -.01, .020)])["status"] == "did_not_pass"
    assert acceptance([first, paired(503, -.03, .0001)])["status"] == "did_not_pass"
    assert acceptance([first, paired(503, -.03, .0021, stable=False)])["status"] == "did_not_pass"


def test_receipt_requires_best_and_terminal_checkpoint_bytes(tmp_path):
    terminal = tmp_path / "checkpoint.pt"
    best = tmp_path / "best_validation.pt"
    terminal.write_bytes(b"terminal")
    best.write_bytes(b"best")
    spec = {"arm": "base_ntp", "seed": 503, "max_grad_norm": 5.0}
    receipt = {**spec, "status": "complete",
        "terminal": {"epoch": 8, "updates": 4760, "end_learning_rate": 0.0,
                     "validation": {"valid_targets": 245511, "cross_entropy": 3.6, "top1_accuracy": .36}},
        "best_validation": {"epoch": 6, "validation": {"cross_entropy": 3.5}},
        "peak_accuracy": {"epoch": 7, "validation": {"top1_accuracy": .37}},
        "terminal_sha256": sha256_file(terminal), "best_validation_sha256": sha256_file(best),
        "numerics": {"optimizer_skips": 0, "nonfinite_updates": 0}}
    check_receipt(tmp_path, spec, receipt)
    best.write_bytes(b"different")
    with pytest.raises(RuntimeError, match="checkpoint hashes"):
        check_receipt(tmp_path, spec, receipt)

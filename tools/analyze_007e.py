"""Verify the historical P2-007D archive and compare seed-502 dynamics on CPU."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
import zipfile


ARMS = ("standard_mtp", "ga_mtp_v1", "calibrated_ga_mtp_v2")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def analyze(root):
    sys.path.insert(0, str(root))
    from audit_arm import audit

    def read(path):
        return json.loads((root / path).read_bytes())

    manifest = read("evidence_manifest.json")["files"]
    mismatches = [name for name, pins in manifest.items()
                  if not (root / name).is_file() or (root / name).stat().st_size != pins["bytes"]
                  or digest(root / name) != pins["sha256"]]
    archive = root / "AIE417_P2-007D_Supervisor_Review.zip"
    zip_sha = digest(archive)
    archive_matches = zip_sha == archive.with_suffix(".zip.sha256").read_text().split()[0]
    with zipfile.ZipFile(archive) as package:
        corrupt_member = package.testzip()
        zip_mismatches = [name for name, pins in manifest.items()
                          if name not in package.namelist() or hashlib.sha256(package.read(name)).hexdigest() != pins["sha256"]]
    receipt = read("execution_receipt.json")
    history = {}
    for run in receipt["runs"]:
        arm = run["arm"]
        audited = audit(arm, run)
        trace = root / "remote" / arm / "exploratory" / arm / "events.jsonl"
        with trace.open(encoding="utf-8") as stream:
            updates = [row for line in stream if (row := json.loads(line))["event"] == "update"]
        groups = [updates[i:i + 595] for i in range(0, len(updates), 595)]
        metrics = read(f"remote/{arm}/exploratory/{arm}/metrics.json")
        epochs = []
        for epoch, rows in zip(metrics["epochs"], groups, strict=True):
            total = sum(row["head1_targets"] for row in rows)
            train_ce = sum(row["head1_loss"] * row["head1_targets"] for row in rows) / total
            aux = [row["dynamic_lambda"] for row in rows if row.get("dynamic_lambda") is not None]
            cosines = [row["gradient_cosine"] for row in rows if row.get("gradient_cosine") is not None]
            epochs.append({"epoch": epoch["epoch"], "training_online_head1_ce": train_ce,
                           "validation": epoch["validation"], "descriptive_ce_gap": epoch["validation"]["cross_entropy"] - train_ce,
                           "mean_adaptive_weight": mean(aux) if aux else None,
                           "nonpositive_cosine_fraction": sum(c <= 0 for c in cosines) / len(cosines) if cosines else None,
                           "clip_fraction": sum(row["grad_norm_before_clip"] > 1 for row in rows) / len(rows),
                           "fp16_scales": dict(Counter(row["fp16_loss_scale"] for row in rows))})
        best = min(epochs, key=lambda row: row["validation"]["cross_entropy"])
        terminal = epochs[-1]
        history[arm] = {"archive_audit": audited, "versioned_kernel": run["versioned_kernel"],
                        "best_validation_ce": best, "matched_epoch_8": epochs[7], "epoch_30_terminal": terminal,
                        "best_to_terminal_validation_ce_delta": terminal["validation"]["cross_entropy"] - best["validation"]["cross_entropy"],
                        "best_to_terminal_training_ce_delta": terminal["training_online_head1_ce"] - best["training_online_head1_ce"],
                        "epochs": epochs}
    assert tuple(history) == ARMS and all(row["archive_audit"]["passed"] for row in history.values())
    return {
        "analyzed_utc": datetime.now(timezone.utc).isoformat(), "task": "P2-007E", "seed": 502,
        "evidence_manifest_entries": len(manifest), "local_file_mismatches": mismatches,
        "zip_sha256_matches": archive_matches, "zip_crc_error_member": corrupt_member,
        "zip_manifest_mismatches": zip_mismatches,
        "arms": history,
        "interpretation": [
            "Training Head 1 CE is target-weighted across online dropout-enabled updates. Validation is the full split at each epoch boundary. Their difference is descriptive.",
            "A decline in training CE with a rise in validation CE after the per-arm validation optimum is consistent with overfitting on this development seed.",
            "P2-007D used constant LR 0.0001 and omitted NTP. Use matched epoch 8 for a same-budget contrast on the three common arms. Epoch 30 and earlier optima answer different descriptive questions.",
            "P2-010 changes LR, schedule and training horizon jointly. The eight-epoch historical prefix controls observed exposure for a descriptive contrast but cannot identify individual hyperparameter effects or independently confirm the historical result.",
            "Checkpoint digests were emitted by the original jobs. This CPU audit checks recorded identities and the archive without independently rehashing the remote weights.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analysis = analyze(args.archive)
    args.output.write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({key: value for key, value in analysis.items() if key not in {"arms", "interpretation"}})
    for arm, row in analysis["arms"].items():
        print(arm, "best epoch", row["best_validation_ce"]["epoch"], "CE change to terminal",
              row["best_to_terminal_training_ce_delta"], row["best_to_terminal_validation_ce_delta"])

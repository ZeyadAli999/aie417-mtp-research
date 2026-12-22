"""Copy a documented allowlist of archived, small scientific evidence files."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = "AIE417_P2-008_P2-009-R1_Supervisor_Review"
CLOSURE = "AIE417_Final_Scientific_Closure"
SOURCES = {
    "held-out": (f"{ARCHIVE}/P2-008/outputs/p2-008", ["held_out_report.json", "registration.json", "runtime.json", "*.metrics.json", "*.receipt.json"]),
    "replay": (f"{ARCHIVE}/P2-008/evidence", ["replay_reverification.json"]),
    "cache": (f"{ARCHIVE}/P2-009-R1/outputs/p2-009-r1", ["benchmark.json", "token_equivalence.json", "science_diagnostics.json", "registration.json", "runtime.json"]),
    "cpu": (f"{ARCHIVE}/P2-009-R1/evidence", ["project_checkpoint_demo.json"]),
    "pilot": ("AIE417_P2-007B_Pilot_Review", ["validation_trajectories.csv", "resources.csv", "decision.json", "per_epoch_controller.json", "pilot_preregistration.json", "execution_receipt.json", "evidence_manifest.json"]),
    "long": ("AIE417_P2-007D_Exploratory_Review", ["validation_trajectories.csv", "terminal_and_descriptive_best.csv", "controller_diagnostics.json", "resource_and_checkpoint_summary.csv", "evidence_manifest.json", "new_cohort_plan.json"]),
    "overnight": ("AIE417_P2-010_Overnight", ["audit_summary_evidence_only.json", "registration.json", "benchmark_audit.json", "validation_training_dynamics.csv"]),
    "confirmation": ("AIE417_P2-007C_Confirmation_Protocol", ["confirmation_registration.json", "CONFIRMATION_PROTOCOL.md"]),
    "clipping": (f"{CLOSURE}/P2-011B/p2-011b", ["validation_endpoints.csv", "comparisons.json", "registration.json", "seed*/epochs.json"]),
    "clipping-audit": (f"{CLOSURE}/P2-011B", ["independent_acceptance.json", "published_checkpoint_inventory.json"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    records = []
    target_root = REPO / "results/review"
    for cohort, (directory, patterns) in SOURCES.items():
        source_root = args.submission / directory
        for pattern in patterns:
            files = sorted(source_root.glob(pattern))
            if not files:
                raise FileNotFoundError(source_root / pattern)
            for source in files:
                relative = source.relative_to(source_root)
                target = target_root / cohort / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                records.append({"source": (Path(directory) / relative).as_posix(),
                                "archive": target.relative_to(REPO).as_posix(),
                                "bytes": target.stat().st_size,
                                "sha256": hashlib.file_digest(target.open("rb"), "sha256").hexdigest()})
    (target_root / "source-manifest.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

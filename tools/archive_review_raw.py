"""Collect original run evidence into a local companion ZIP without model weights."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
CREDENTIAL = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|HF_TOKEN[=:]\s*hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{20,})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", required=True, type=Path)
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = ROOT / "results/phase2_final_validation/evidence_manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    official = {}
    for run in manifest["runs"]:
        shard = run["kernel"].replace("/", "_")
        for kind in ("metrics", "events"):
            entry = run[kind]
            path = args.official / shard / entry["path"]
            official["P2-005/" + shard + "/" + entry["path"]] = (path, entry["sha256"])
    for shard in manifest["shards"]:
        name = shard["kernel"].replace("/", "_")
        folder = args.official / name
        for path in sorted(folder.rglob("*.json")):
            if path.name == "metrics.json":
                continue
            key = "P2-005/" + name + "/" + path.relative_to(folder).as_posix()
            official[key] = (path, None)
    groups = {
        "P2-007B": ("AIE417_P2-007B_Pilot_Review/remote/pilot", 3),
        "P2-007D": ("AIE417_P2-007D_Exploratory_Review/remote", 3),
        "P2-010": ("AIE417_P2-010_Overnight/verified_remote/training/p2-010-training", 4),
        "P2-011B": ("AIE417_Final_Scientific_Closure/P2-011B/p2-011b", 6),
    }
    for group, (directory, expected) in groups.items():
        folder = args.submission / directory
        events = sorted(folder.rglob("events.jsonl"))
        assert len(events) == expected
        for path in events:
            for item in [path, *sorted(path.parent.glob("*.json"))]:
                official[group + "/" + item.relative_to(folder).as_posix()] = (item, None)
    index = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for name, (path, expected) in sorted(official.items()):
            body = path.read_bytes()
            sha = hashlib.sha256(body).hexdigest()
            if expected and sha != expected:
                raise ValueError(f"Original evidence mismatch: {name}")
            if CREDENTIAL.search(body):
                raise ValueError(f"Credential pattern requires review: {name}")
            archive.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED, compresslevel=7)
            index.append({"path": name, "bytes": len(body), "sha256": sha})
        archive.writestr(ZipInfo("RAW-MANIFEST.json"), json.dumps(index, indent=2) + "\n",
                         compress_type=ZIP_DEFLATED, compresslevel=7)
    with ZipFile(args.output) as archive:
        assert archive.testzip() is None
        for entry in index:
            with archive.open(entry["path"]) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]
        assert sum(name.endswith("/events.jsonl") for name in archive.namelist()) == 31
    print(f"Verified 31 training event streams and {len(index)} archived source files; CRC and per-member SHA-256 passed.")


if __name__ == "__main__":
    main()

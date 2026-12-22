"""Export and verify one local release ZIP from a clean review commit."""
import argparse
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{25,}|KGAT_[A-Za-z0-9]{20,})")
BINARY_WEIGHTS = {".pt", ".pth", ".ckpt", ".safetensors", ".parquet", ".pem", ".key"}
REQUIRED = {"README.md", "paper/final/manuscript.pdf", "paper/final/manuscript.tex",
            "review/slides/defense.pdf", "review/slides/defense.tex", "review/RUBRIC.md",
            "review/CLAIMS.md", "review/HANDOFF.md", "review/DEFENSE.md", "review/SUBMISSION.md", "dashboard/index.html",
            "review/receipts/cpu-demo.json", "review/receipts/pytest.txt", "review/receipts/dashboard.txt",
            "review/receipts/presentation-laptop.json", "review/receipts/public-release.txt",
            "review/RELEASE.md", "tools/launch-defense.cmd"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def write_member(archive, name, data):
    archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=7)


def build(output, raw):
    if git("status", "--porcelain"):
        raise RuntimeError("Commit the reviewed source and artifacts before packaging.")
    branch = git("branch", "--show-current").decode().strip()
    commit = git("rev-parse", "HEAD").decode().strip()
    archive_bytes = git("archive", "--format=zip", "HEAD")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(io.BytesIO(archive_bytes)) as repo:
        files = {name: repo.read(name) for name in repo.namelist() if not name.endswith("/")}
    if not REQUIRED <= files.keys():
        raise ValueError(f"Missing deliverables: {sorted(REQUIRED - files.keys())}")
    for name, body in files.items():
        path = PurePosixPath(name)
        if len(body) >= 100 * 1024**2:
            raise ValueError(f"File reaches GitHub's per-file size limit: {name}")
        if path.suffix in BINARY_WEIGHTS or path.name in {"kaggle.json", ".env", "credentials.json"}:
            raise ValueError(f"Unexpected sensitive file class: {name}")
        if path.suffix in {".md", ".txt", ".json", ".csv", ".py", ".js", ".tex", ".yml", ".ps1"} and SECRET.search(body):
            raise ValueError(f"Credential pattern requires review: {name}")
    for entry in json.loads(files["results/review/source-manifest.json"]):
        assert sha(files[entry["archive"]]) == entry["sha256"], entry["archive"]
    with ZipFile(raw) as companion:
        assert companion.testzip() is None
        index = json.loads(companion.read("RAW-MANIFEST.json"))
        for item in index:
            with companion.open(item["path"]) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]
        assert sum(item["path"].endswith("/events.jsonl") for item in index) == 31
    with raw.open("rb") as stream:
        raw_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    release = {
        "status": "local supervisor review candidate",
        "branch": branch,
        "commit": commit,
        "raw_evidence_companion": {"file": "raw/" + raw.name, "bytes": raw.stat().st_size, "sha256": raw_digest},
        "review_gate": ["owner approval to publish and submit", "author contribution verification",
                        "code licensing decision", "provisional speaking allocation", "classroom projector setup"],
        "files": [{"path": n, "bytes": len(b), "sha256": sha(b)} for n, b in sorted(files.items())],
    }
    files["RELEASE-MANIFEST.json"] = (json.dumps(release, indent=2) + "\n").encode()
    checksums = "".join(f"{sha(b)}  {n}\n" for n, b in sorted(files.items()))
    raw_member = release["raw_evidence_companion"]["file"]
    checksums += f"{raw_digest}  {raw_member}\n"
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=7) as bundle:
        for name, body in sorted(files.items()):
            write_member(bundle, name, body)
        bundle.write(raw, raw_member, compress_type=ZIP_STORED)
        write_member(bundle, "SHA256SUMS", checksums.encode())
    with ZipFile(output) as bundle:
        assert bundle.testzip() is None and len(bundle.namelist()) == len(files) + 2
        for line in bundle.read("SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ", 1)
            with bundle.open(name) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, name
    (output.parent / "RELEASE-MANIFEST.json").write_bytes(files["RELEASE-MANIFEST.json"])
    (output.parent / "SHA256SUMS").write_text(checksums, encoding="utf-8", newline="\n")
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    external_checksums = f"{digest}  {output.name}\n"
    if raw.resolve().parent == output.resolve().parent:
        external_checksums += f"{raw_digest}  {raw.name}\n"
    (output.parent / "ARCHIVE-SHA256SUMS").write_text(
        external_checksums, encoding="utf-8", newline="\n")
    print(f"Packaged {branch} {commit}; {len(files)} archive entries verified plus checksums.")
    print("Tracked source bytes, raw evidence archive integrity and credential-pattern checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("raw_evidence", type=Path)
    args = parser.parse_args()
    build(args.output, args.raw_evidence)

"""Launch the frozen Phase 1 variants sequentially with persistent local logs."""
import argparse
from contextlib import contextmanager
from datetime import UTC, datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys


@contextmanager
def run_lock(path):
    with path.open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
        # Closing the file releases the lock, including on process exit.


def validate_frozen(frozen, identity):
    expected = dict(frozen["training"])
    actual = dict(identity["config"])
    variant = actual.pop("variant")
    if actual != expected or variant not in frozen["variants"]:
        raise ValueError("Training flags differ from the frozen experiment")
    if any(identity["data"].get(key) != value for key, value in frozen["data"].items()):
        raise ValueError("Prepared metadata differs from the frozen experiment")
    if identity["prepared_sha256"] != frozen["prepared_sha256"]:
        raise ValueError("Prepared split files differ from the frozen experiment")
    if identity["initial_backbone_sha256"] != frozen["initial_backbone_sha256"]:
        raise ValueError("Pretrained backbone differs from the verified starting weights")
    provenance = identity["provenance"]
    if not provenance["source_commit"] or provenance["tracked_tree_dirty"]:
        raise ValueError("Frozen runs require a clean, committed source tree")
    if provenance["hardware"] != frozen["hardware"]:
        raise ValueError("GPU differs from the frozen experiment")


def launch(config_path, data, output, resume):
    frozen = json.loads(config_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output / "launcher.lock"), (output / "launcher.jsonl").open("a", encoding="utf-8") as journal:
        def report(event, **values):
            print(json.dumps({"utc": datetime.now(UTC).isoformat(), "event": event, **values}),
                  file=journal, flush=True)

        try:
            if shutil.disk_usage(output).free < 8 * 1024**3:
                raise RuntimeError("At least 8 GiB free is required for both variants and atomic checkpoint writes")
            for variant in frozen["variants"]:
                run = output / variant
                complete = run / "metrics.json"
                if complete.exists():
                    if not resume:
                        raise FileExistsError("Existing run found. Use --resume instead.")
                    previous = json.loads(complete.read_text(encoding="utf-8"))
                    if (previous["frozen_experiment"] != frozen or
                            previous["optimizer_updates"] != frozen["training"]["updates"] or
                            not (run / "checkpoint.pt").is_file()):
                        raise ValueError(f"Existing {variant} result is incomplete or incompatible")
                    report("already_complete", variant=variant)
                    continue
                command = [sys.executable, "-u", "-m", "mtp.train", "--variant", variant,
                           "--data", str(data), "--output", str(run), "--experiment-config", str(config_path)]
                for name, value in frozen["training"].items():
                    flag = "--" + name.replace("_", "-")
                    if value is True:
                        command.append(flag)
                    elif value is not False and value is not None:
                        command.extend([flag, str(value)])
                if run.exists() and any(p.name != "run.lock" for p in run.iterdir()):
                    paths = sorted((run / "recovery").glob("update-*.pt"))
                    if not resume or not paths:
                        raise ValueError(f"{variant} already started and needs an explicit recoverable checkpoint")
                    command.extend(["--resume", str(paths[-1])])
                with (output / f"{variant}.console.log").open("a", encoding="utf-8") as log:
                    with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as child:
                        report("running", variant=variant, child_pid=child.pid)
                        status = child.wait()
                report("exited", variant=variant, exit_code=status)
                if status != 0 or not complete.exists():
                    raise RuntimeError(f"{variant} did not finish (exit code {status}); see {variant}.console.log")
            report("completed")
        except (Exception, KeyboardInterrupt) as error:
            report("failed", error_type=type(error).__name__, message=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/phase1.json"))
    parser.add_argument("--data", type=Path, default=Path("data/wikitext2-128"))
    parser.add_argument("--output", type=Path, default=Path("runs/phase1-controlled"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    launch(args.config, args.data, args.output, args.resume)


if __name__ == "__main__":
    main()

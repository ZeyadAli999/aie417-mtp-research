"""Recovery checkpoints and experiment provenance."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile

import numpy as np
import torch


def atomic_write(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(path, lambda f: f.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode()))


def atomic_save(path, value):
    atomic_write(path, lambda f: torch.save(value, f))


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def backbone_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.lm.state_dict().items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def capture_rng(device):
    # Store simple objects and tensors so weights_only loading remains available.
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(), "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "numpy": (name, keys.tolist(), position, has_gauss, cached_gaussian),
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    name, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def provenance(device):
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                         cwd=root, text=True).strip() != ""
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    packages = {name: version(name) for name in (
        "torch", "transformers", "numpy", "datasets", "huggingface-hub", "tokenizers", "pyarrow", "fsspec"
    )}
    return {"source_commit": commit, "tracked_tree_dirty": dirty, "packages": packages,
            "python": platform.python_version(), "os": platform.system(),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "cuda_runtime": torch.version.cuda}


def recoveries(directory):
    return sorted(directory.glob("update-*.pt"))


def save_recovery(directory, model, optimizer, scaler, state, identity, device, keep):
    directory.mkdir(exist_ok=True)
    path = directory / f"update-{len(state['history']):09d}.pt"
    atomic_save(path, {
        "recovery_version": 1, "identity": identity, "state": state, "rng": capture_rng(device),
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
    })
    for old in recoveries(directory)[:-keep]:
        old.unlink()
    return path


def restore_recovery(path, model, optimizer, scaler, identity, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("recovery_version") != 1:
        raise ValueError("Unsupported recovery format")
    if checkpoint["identity"] != identity:
        keys = [key for key in identity if checkpoint["identity"].get(key) != identity[key]]
        raise ValueError("Incompatible recovery checkpoint: " + ", ".join(keys))
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(checkpoint["scaler"])
    restore_rng(checkpoint["rng"], device)
    return checkpoint["state"]

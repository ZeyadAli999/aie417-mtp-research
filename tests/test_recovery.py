import random

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset
from transformers import GPT2Config, GPT2LMHeadModel

from mtp.model import Predictor
from mtp.recovery import atomic_save, restore_recovery, save_recovery
from mtp.train import initial_state, train_updates


def make_trainer(variant="mtp"):
    config = GPT2Config(vocab_size=13, n_positions=12, n_layer=1, n_embd=8, n_head=2,
                        resid_pdrop=0.2, embd_pdrop=0.2, attn_pdrop=0.2)
    model = Predictor(GPT2LMHeadModel(config), variant)
    return model, torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False), torch.amp.GradScaler(
        "cuda", enabled=False
    )


def test_interrupted_training_exactly_matches_uninterrupted(tmp_path):
    device = torch.device("cpu")
    ids = torch.arange(20).view(5, 4) % 13
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]]).bool()
    data = TensorDataset(ids, mask)
    config = {"seed": 417, "batch_size": 1, "precision": "fp32", "lambda_aux": 0.5, "checkpoint_every": 2}
    identity = {"config": config, "prepared_sha256": {"train": "test"}}
    saved = []

    def seed():
        torch.manual_seed(417)
        np.random.seed(417)
        random.seed(417)

    def train(trainer, state, updates, save=False):
        def checkpoint():
            if save:
                saved.append(save_recovery(tmp_path, *trainer, state, identity, device, 2))

        train_updates(*trainer, data, state, config, device, updates, lambda *_, **__: None, checkpoint)

    seed()
    continuous = make_trainer()
    full = initial_state()
    train(continuous, full, 7)
    expected_random = (torch.rand(1).item(), np.random.random(), random.random())

    seed()
    paused = make_trainer()
    partial = initial_state()
    train(paused, partial, 3, save=True)
    assert (partial["epoch"], partial["next_batch"]) == (0, 4)
    restarted = make_trainer()
    np.random.random()
    random.random()
    with pytest.raises(ValueError, match="Incompatible recovery checkpoint: config"):
        restore_recovery(saved[-1], *restarted, {"config": {}, "prepared_sha256": identity["prepared_sha256"]}, device)
    recovered = restore_recovery(saved[-1], *restarted, identity, device)
    train(restarted, recovered, 7, save=True)
    assert sorted(path.name for path in tmp_path.glob("update-*.pt")) == ["update-000000006.pt", "update-000000007.pt"]
    assert recovered["history"] == full["history"]
    assert recovered["tokens_processed"] == full["tokens_processed"] == 22
    assert (torch.rand(1).item(), np.random.random(), random.random()) == expected_random
    for expected, actual in zip(continuous[0].parameters(), restarted[0].parameters()):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for name, tensor in continuous[1].state[expected].items():
            torch.testing.assert_close(restarted[1].state[actual][name], tensor, atol=0, rtol=0)


def test_atomic_save_preserves_existing_file_if_writer_fails(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    atomic_save(path, {"update": 1})

    def fail(value, file):
        file.write(b"partial content")
        raise OSError("simulated disk error")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="simulated disk error"):
        atomic_save(path, {"update": 2})
    assert torch.load(path, weights_only=True) == {"update": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_adaptive_epoch_training_resumes_before_boundary_validation(tmp_path):
    device = torch.device("cpu")
    ids = torch.arange(16).view(4, 4) % 13
    mask = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 0, 0]]).bool()
    data = TensorDataset(ids, mask)
    config = {"epochs": 2, "seed": 417, "batch_size": 1, "precision": "fp32", "lambda_aux": 0.5,
              "checkpoint_every": 99}
    identity = {"config": config}
    paths = []

    def train(trainer, state, stop=None, save=False):
        def checkpoint():
            if save:
                paths.append(save_recovery(tmp_path, *trainer, state, identity, device, 2))

        def validate():
            trainer[0].eval()
            return {"valid_targets": 7}

        train_updates(*trainer, data, state, config, device, stop, lambda *_, **__: None,
                      checkpoint, validate_epoch=validate)

    torch.manual_seed(417)
    continuous, full = make_trainer("ga_mtp"), dict(initial_state(), epoch_history=[])
    train(continuous, full)
    torch.manual_seed(417)
    paused, partial = make_trainer("ga_mtp"), dict(initial_state(), epoch_history=[])
    train(paused, partial, stop=3, save=True)
    assert (partial["epoch"], len(partial["epoch_history"])) == (0, 0)
    restarted = make_trainer("ga_mtp")
    recovered = restore_recovery(paths[-1], *restarted, identity, device)
    train(restarted, recovered, save=True)
    assert recovered["history"] == full["history"]
    assert recovered["tokens_processed"] == 18
    assert [(record["epoch"], record["optimizer_updates"]) for record in recovered["epoch_history"]] == [(1, 3), (2, 6)]
    assert all(record["validation"] == {"valid_targets": 7} for record in recovered["epoch_history"])
    assert any(step["zero_weight_reason"] == "no_aux_targets" for step in recovered["history"])
    assert [p.name for p in paths[-2:]] == ["update-000000003.pt", "update-000000006.pt"]
    for expected, actual in zip(continuous[0].parameters(), restarted[0].parameters()):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

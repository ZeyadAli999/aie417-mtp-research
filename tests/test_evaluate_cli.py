import json
import sys

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from mtp.data import pack_documents
from mtp.evaluate import main
from mtp.model import Predictor


def test_evaluation_cli_defaults_to_full_validation_with_head_one(monkeypatch, tmp_path, capsys):
    prepared = {
        "dataset": "fixture", "dataset_revision": "fixed", "dataset_config": "toy",
        "model": "fixture", "model_revision": "fixed", "sequence_length": 4,
        "packing_version": 1, "eos_id": 0, "pad_id": 0,
        "splits": {"validation": {"head1_targets": 3}},
    }
    (tmp_path / "stats.json").write_text(json.dumps(prepared), encoding="utf-8")
    ids, lengths = pack_documents([[1, 2], [3]], eos_id=0, sequence_length=4)
    np.savez(tmp_path / "validation.npz", input_ids=ids, lengths=lengths)
    config = GPT2Config(vocab_size=7, n_positions=4, n_layer=1, n_embd=8, n_head=2)
    model = Predictor(GPT2LMHeadModel(config), "mtp")
    with torch.no_grad():
        model.lm.lm_head.weight.zero_()
        model.aux.weight.fill_(1.0)
    checkpoint = tmp_path / "model.pt"
    model.save_checkpoint(checkpoint, {"data": prepared})
    monkeypatch.setattr(sys, "argv", [
        "mtp.evaluate", "--checkpoint", str(checkpoint), "--data", str(tmp_path),
        "--device", "cpu", "--precision", "fp32",
    ])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["split"] == "validation"
    assert result["valid_targets"] == 3
    assert result["perplexity"] == pytest.approx(7.0)
    assert result["top1_accuracy"] == pytest.approx(2 / 3)

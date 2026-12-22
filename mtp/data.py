"""Prepare the official WikiText-2 raw splits independently."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

MODEL_ID = "distilbert/distilgpt2"
MODEL_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"
DATASET_ID = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_CONFIG = "wikitext-2-raw-v1"
SPLITS = ("train", "validation", "test")
TITLE = re.compile(r"\s*=\s+[^=\s].*?\s+=\s*")


def group_documents(rows):
    """WikiText stores articles as rows. Only level-one titles start articles."""
    current = []
    for row in rows:
        if TITLE.fullmatch(row.rstrip("\r\n")) and any(line.strip() for line in current):
            yield "".join(current)
            current = []
        current.append(row if row.endswith("\n") else row + "\n")
    if any(line.strip() for line in current):
        yield "".join(current)


def pack_documents(documents, eos_id: int, sequence_length: int):
    """Use fixed, nonoverlapping windows within each article, retaining its tail."""
    sequences, lengths = [], []
    for document in documents:
        tokens = [*document, eos_id]
        for start in range(0, len(tokens), sequence_length):
            block = tokens[start : start + sequence_length]
            lengths.append(len(block))
            sequences.append(block + [eos_id] * (sequence_length - len(block)))
    ids = np.asarray(sequences, dtype=np.int32).reshape(-1, sequence_length)
    return ids, np.asarray(lengths, dtype=np.int32)


class PackedSplit(Dataset):
    def __init__(self, directory: Path, split: str):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        with np.load(directory / f"{split}.npz", allow_pickle=False) as packed:
            self.ids = packed["input_ids"]
            self.lengths = packed["lengths"]
        self.positions = torch.arange(self.ids.shape[1])

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        ids = torch.from_numpy(self.ids[index]).long()
        return ids, self.positions < int(self.lengths[index])


def prepare(output: Path, sequence_length: int, model_revision: str, dataset_revision: str, *, splits=SPLITS):
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    if sequence_length < 3:
        raise ValueError("Sequence length must allow a t+2 target (at least 3)")
    if not splits or len(set(splits)) != len(splits) or not set(splits).issubset(SPLITS):
        raise ValueError("Select one or more distinct official splits")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output}")
    api = HfApi()
    if not re.fullmatch(r"[a-f0-9]{40}", model_revision):
        model_revision = api.model_info(MODEL_ID, revision=model_revision).sha
    if not re.fullmatch(r"[a-f0-9]{40}", dataset_revision):
        dataset_revision = api.dataset_info(DATASET_ID, revision=dataset_revision).sha
    snapshot = Path(snapshot_download(
        DATASET_ID, repo_type="dataset", revision=dataset_revision,
        allow_patterns=[f"{DATASET_CONFIG}/{split}-*.parquet" for split in splits],
    ))
    paths = {split: sorted(str(p) for p in (snapshot / DATASET_CONFIG).glob(f"{split}-*.parquet"))
             for split in splits}
    if any(not files for files in paths.values()):
        raise FileNotFoundError("The pinned WikiText snapshot is missing an official split")
    raw = load_dataset("parquet", data_files=paths)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_revision)
    if sequence_length > tokenizer.model_max_length:
        raise ValueError("Sequence length exceeds the tokenizer context limit")
    tokenizer.pad_token = tokenizer.eos_token
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": MODEL_ID, "model_revision": model_revision, "dataset": DATASET_ID,
        "dataset_revision": dataset_revision, "dataset_config": DATASET_CONFIG,
        "sequence_length": sequence_length, "eos_id": tokenizer.eos_token_id,
        "pad_id": tokenizer.pad_token_id, "packing_version": 1, "splits": {},
    }
    for split in splits:
        documents = list(group_documents(raw[split]["text"]))
        encoded = tokenizer(documents, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        ids, lengths = pack_documents(encoded, tokenizer.eos_token_id, sequence_length)
        np.savez_compressed(output / f"{split}.npz", input_ids=ids, lengths=lengths)
        metadata["splits"][split] = {
            "raw_rows": len(raw[split]), "documents": len(documents), "sequences": len(lengths),
            "sequences_with_head1_targets": int(np.count_nonzero(lengths > 1)),
            "content_tokens": int(lengths.sum()) - len(documents), "inserted_eos": len(documents),
            "nonpad_tokens": int(lengths.sum()), "pad_positions": int(ids.size - lengths.sum()),
            "head1_targets": int(np.maximum(lengths - 1, 0).sum()),
            "head2_targets": int(np.maximum(lengths - 2, 0).sum()),
        }
    summary = json.dumps(metadata, indent=2)
    (output / "stats.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/wikitext2-128"))
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--dataset-revision", default=DATASET_REVISION)
    parser.add_argument("--split", action="append", choices=SPLITS, help="Prepare only the selected split(s)")
    args = parser.parse_args()
    prepare(args.output, args.sequence_length, args.model_revision, args.dataset_revision, splits=args.split or SPLITS)


if __name__ == "__main__":
    main()

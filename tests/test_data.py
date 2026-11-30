import numpy as np
import torch

from mtp.data import PackedSplit, group_documents, pack_documents


def test_wikitext_articles_keep_subheadings_and_do_not_cross_documents():
    rows = ["", " = First = \n", "words\n", " = = Subheading = = \n", "", " = Second = \n", "tail\n"]
    docs = list(group_documents(rows))
    assert docs == ["\n = First = \nwords\n = = Subheading = = \n\n", " = Second = \ntail\n"]
    ids, lengths = pack_documents([[1, 2, 3, 4], [5]], eos_id=0, sequence_length=3)
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0], [5, 0, 0]]
    assert lengths.tolist() == [3, 2, 2]
    repeated = pack_documents([[1, 2, 3, 4], [5]], eos_id=0, sequence_length=3)
    assert all(np.array_equal(left, right) for left, right in zip((ids, lengths), repeated))


def test_packed_split_uses_positions_to_distinguish_eos_from_padding(tmp_path):
    ids, lengths = pack_documents([[4, 5]], eos_id=0, sequence_length=4)
    np.savez(tmp_path / "train.npz", input_ids=ids, lengths=lengths)
    tokens, mask = PackedSplit(tmp_path, "train")[0]
    assert torch.equal(tokens, torch.tensor([4, 5, 0, 0]))
    assert torch.equal(mask, torch.tensor([True, True, True, False]))

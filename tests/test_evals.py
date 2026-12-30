"""Stockfish-evaluation shards: scores must land on the right side and move."""

import json

import chess
import numpy as np
import pytest
import torch

from chessml.data.evals import cp_to_value, ingest, position_from_record
from chessml.data.selfplay import SelfPlayDataset, is_selfplay_dir
from chessml.encoding import encode_planes, move_to_index, unpack_planes


def record(fen, *pvs, depth=30):
    return {"fen": fen, "evals": [{"depth": depth, "knodes": 1, "pvs": list(pvs)}]}


BLACK_BETTER = "7r/1p3k2/p1bPR3/5p2/2B2P1p/8/PP4P1/3K4 b - -"


def test_scores_are_flipped_to_the_side_to_move():
    """The file scores for White; the net is trained for the mover."""
    _, idx, prob, value = position_from_record(
        record(BLACK_BETTER, {"cp": -300, "line": "f7g7"}, {"cp": 100, "line": "h8d8"})
    )
    assert value == pytest.approx(cp_to_value(300))
    assert idx[0] == move_to_index(chess.Move.from_uci("f7g7"), chess.BLACK)
    assert prob[0] > 0.95


def test_a_faster_mate_outranks_a_slower_one_and_any_score():
    fen = "6k1/6p1/8/4K3/4NN2/8/8/8 w - -"
    _, _, prob, value = position_from_record(
        record(fen, {"mate": 2, "line": "e5e6"}, {"mate": 20, "line": "e4d6"}, {"cp": 900, "line": "e4g5"})
    )
    assert prob[0] > prob[1] > prob[2]
    assert value > 0.99


def test_castling_in_king_takes_rook_notation():
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -"
    _, idx, _, _ = position_from_record(record(fen, {"cp": 0, "line": "e1h1 e8a8"}))
    assert idx[0] == move_to_index(chess.Move.from_uci("e1g1"))


def test_value_comes_from_the_deepest_and_policy_from_the_widest():
    r = record(BLACK_BETTER, {"cp": -50, "line": "f7g7"}, depth=60)
    r["evals"] += record(BLACK_BETTER, {"cp": 0, "line": "h8d8"}, {"cp": 0, "line": "h8a8"}, depth=20)["evals"]
    _, _, prob, value = position_from_record(r)
    assert value == pytest.approx(cp_to_value(50))
    assert (prob > 0).sum() == 2


def test_shards_are_readable_by_the_trainer(tmp_path):
    source = tmp_path / "in.jsonl"
    rows = [record(BLACK_BETTER, {"cp": -50, "line": "f7g7"}), record(BLACK_BETTER, {"cp": 0, "line": "a1a1"})]
    source.write_text("\n".join(json.dumps(r) for r in rows * 3) + "\nnot json\n")
    out = tmp_path / "out"
    assert ingest(source, out, max_positions=100, shard_size=2, workers=1) == 3  # bad rows dropped
    assert is_selfplay_dir(out)

    data = SelfPlayDataset(out)
    one, many = data[1], data.batch([0, 1, 2])
    for single, batched in zip(one, many):
        assert torch.allclose(single, batched[1])
    planes = encode_planes(chess.Board(BLACK_BETTER + " 0 1"))
    assert np.array_equal(one[0][:17].numpy(), planes.astype(np.float32))
    assert one[2].sum() == pytest.approx(1.0)


def test_batch_loader_covers_every_position_once():
    from chessml.data.dataset import BatchLoader, split_dataset

    class Source:
        def __len__(self):
            return 100

        def batch(self, rows):
            return list(rows)

    train_set, val_set = split_dataset(Source(), 0.1)
    loader = BatchLoader(train_set, 16, shuffle=True)
    seen = [i for batch in loader for i in batch]
    assert sorted(seen) == list(range(90)) and seen != sorted(seen)
    assert len(list(loader)) == len(loader) == 6
    assert len(list(BatchLoader(train_set, 16, drop_last=True))) == 5

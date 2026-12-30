"""Self-play: game generation, the shard format, and training on it.

Everything runs at a handful of simulations against an untrained net --
the point is that the loop is correct end to end, not that the games are
any good. Playing strength is a compute question, not a correctness one.
"""

from __future__ import annotations

import chess
import numpy as np
import pytest
import torch

from chessml.data.selfplay import (
    SelfPlayDataset,
    is_selfplay_dir,
    soft_cross_entropy,
    top1_agreement,
)
from chessml.encoding import POLICY_SIZE, index_to_move, move_to_index
from chessml.engine import PolicyEngine
from chessml.mcts import MCTSConfig, MCTSEngine
from chessml.model import ChessNet, ModelConfig
from chessml.selfplay import POLICY_WIDTH, SelfPlayConfig, generate, play_game, write_shard

SMALL = ModelConfig(blocks=2, channels=32)
FAST = SelfPlayConfig(simulations=6, max_moves=14, temperature_moves=4, resign_threshold=None)


@pytest.fixture(scope="module")
def engine() -> MCTSEngine:
    torch.manual_seed(0)
    return MCTSEngine(PolicyEngine(ChessNet(SMALL)), MCTSConfig(simulations=6))


def test_plays_a_game_and_records_every_move(engine):
    record = play_game(engine, FAST, seed=0)

    assert record.plies == len(record.positions)
    assert record.plies > 0
    assert record.result in {"1-0", "0-1", "1/2-1/2"}
    assert record.reason


def test_values_alternate_with_the_side_to_move(engine):
    """The result is one number; each position is labelled with it from
    *that* mover's point of view. Getting this backwards teaches the net
    that losing is good on every other move."""
    record = play_game(engine, FAST, seed=1)
    record.result = "1-0"

    values = record.values()

    for position, value in zip(record.positions, values):
        assert value == (1.0 if position.turn == chess.WHITE else -1.0)


def test_draws_label_every_position_zero(engine):
    record = play_game(engine, FAST, seed=2)
    record.result = "1/2-1/2"

    assert (record.values() == 0.0).all()


def test_policy_targets_are_normalised_distributions(engine):
    record = play_game(engine, FAST, seed=3)

    for position in record.positions:
        assert position.policy_idx.shape == (POLICY_WIDTH,)
        assert position.policy_prob.shape == (POLICY_WIDTH,)
        assert position.policy_prob.sum() == pytest.approx(1.0, abs=1e-5)
        assert (position.policy_prob >= 0).all()
        assert (position.policy_idx >= 0).all()
        assert (position.policy_idx < POLICY_SIZE).all()


def test_policy_indices_decode_to_legal_moves(engine):
    """The stored index must round-trip back to the move the search
    actually considered -- a silent encoding slip here would train the net
    towards nonsense."""
    board = chess.Board()
    result = engine.search(board, simulations=8)
    moves, probs = result.policy()

    for move, prob in zip(moves, probs):
        if prob <= 0:
            continue
        index = move_to_index(move, board.turn)
        assert index_to_move(index, board.turn, board) == move


def test_resignation_ends_a_hopeless_game_early(engine, monkeypatch):
    """Playing out a lost position costs a full game's compute and teaches
    little, so a confidently lost evaluation stops it."""
    config = SelfPlayConfig(simulations=4, max_moves=100, temperature_moves=0,
                            resign_threshold=-0.5, resign_confirm=2)

    real_search = engine.search

    def hopeless(board, **kwargs):
        result = real_search(board, **kwargs)
        result.value = -0.99
        return result

    monkeypatch.setattr(engine, "search", hopeless)
    record = play_game(engine, config, seed=4)

    assert record.reason == "resignation"
    assert record.plies < 100
    assert record.result in {"1-0", "0-1"}


@pytest.mark.parametrize("loser,expected", [(chess.WHITE, "0-1"), (chess.BLACK, "1-0")])
def test_resignation_is_credited_to_the_right_side(engine, monkeypatch, loser, expected):
    """Honest values alternate sign each ply. The counter used to reset on
    every one of them, and the result went to the side that resigned."""
    config = SelfPlayConfig(simulations=4, max_moves=60, resign_threshold=-0.9, resign_confirm=3)
    real_search = engine.search

    def lopsided(board, **kwargs):
        result = real_search(board, **kwargs)
        result.value = -0.99 if board.turn == loser else 0.99
        return result

    monkeypatch.setattr(engine, "search", lopsided)
    record = play_game(engine, config, seed=2)

    assert (record.reason, record.result) == ("resignation", expected)


def test_shards_round_trip_through_the_dataset(engine, tmp_path):
    games = [play_game(engine, FAST, seed=s) for s in (5, 6)]
    expected = sum(len(g.positions) for g in games)

    written = write_shard(tmp_path / "selfplay_00000.npz", games)
    assert written == expected
    assert is_selfplay_dir(tmp_path)

    dataset = SelfPlayDataset(tmp_path)
    assert len(dataset) == expected

    x, idx, prob, value = dataset[0]
    assert x.shape == (18, 8, 8)
    assert idx.shape == (POLICY_WIDTH,) and idx.dtype == torch.int64
    assert prob.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert -1.0 <= value.item() <= 1.0


def test_generate_writes_shards_and_reports(engine, tmp_path):
    stats = generate(engine, tmp_path, games=3, config=FAST, games_per_shard=2, verbose=False)

    assert stats["games"] == 3
    assert stats["positions"] > 0
    assert sum(stats["results"].values()) == 3
    assert len(list(tmp_path.glob("selfplay_*.npz"))) == 2
    assert len(SelfPlayDataset(tmp_path)) == stats["positions"]


def test_soft_cross_entropy_matches_the_dense_equivalent():
    """Sparse gathering must give the same loss as scattering into a full
    4672-wide target -- the sparse form exists only to avoid ten megabytes
    of zeros per batch."""
    torch.manual_seed(0)
    logits = torch.randn(4, POLICY_SIZE)
    idx = torch.randint(0, POLICY_SIZE, (4, POLICY_WIDTH))
    raw = torch.rand(4, POLICY_WIDTH)
    prob = raw / raw.sum(dim=1, keepdim=True)

    dense = torch.zeros(4, POLICY_SIZE)
    dense.scatter_add_(1, idx, prob)

    sparse_loss = soft_cross_entropy(logits, idx, prob)
    dense_loss = -(dense * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()

    assert sparse_loss.item() == pytest.approx(dense_loss.item(), abs=1e-5)


def test_soft_cross_entropy_is_minimised_by_the_target():
    """Matching the target must score better than contradicting it, or
    training pushes the net the wrong way."""
    idx = torch.tensor([[3, 7]])
    prob = torch.tensor([[0.75, 0.25]])
    agreeing = torch.full((1, POLICY_SIZE), -10.0)
    agreeing[0, 3], agreeing[0, 7] = 4.0, 3.0
    disagreeing = torch.full((1, POLICY_SIZE), -10.0)
    disagreeing[0, 3], disagreeing[0, 7] = 3.0, 4.0

    assert soft_cross_entropy(agreeing, idx, prob) < soft_cross_entropy(disagreeing, idx, prob)


def test_top1_agreement_compares_against_the_most_visited_move():
    idx = torch.tensor([[11, 22], [33, 44]])
    prob = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    logits = torch.full((2, POLICY_SIZE), -5.0)
    logits[0, 11] = 9.0  # matches the most-visited move
    logits[1, 33] = 9.0  # does not (44 was more visited)

    assert top1_agreement(logits, idx, prob).item() == pytest.approx(0.5)


def test_training_on_selfplay_shards_reduces_the_loss(engine, tmp_path):
    """The end of the loop: games in, a net that fits them better out."""
    from torch.utils.data import DataLoader

    generate(engine, tmp_path, games=2, config=FAST, games_per_shard=2, verbose=False)
    loader = DataLoader(SelfPlayDataset(tmp_path), batch_size=8, shuffle=True)

    torch.manual_seed(0)
    model = ChessNet(SMALL)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x, idx, prob, value = next(iter(loader))
    before = soft_cross_entropy(model(x)[0], idx, prob).item()
    for _ in range(12):
        logits, pred = model(x)
        loss = soft_cross_entropy(logits, idx, prob) + torch.nn.functional.mse_loss(pred, value)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    after = soft_cross_entropy(model(x)[0], idx, prob).item()

    assert after < before

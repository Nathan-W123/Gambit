"""Engine tests, run against an untrained net.

The point is not move quality -- random weights play terribly -- but that the
plumbing is sound: legal moves only, no crashes in odd positions, and an
inference latency that fits inside a bullet clock.
"""

from __future__ import annotations

import time

import chess
import pytest
import torch

from chessml.engine import PolicyEngine, budget_ms
from chessml.model import ChessNet, ModelConfig

SMALL = ModelConfig(blocks=2, channels=32)


@pytest.fixture(scope="module")
def engine() -> PolicyEngine:
    torch.manual_seed(0)
    return PolicyEngine(ChessNet(SMALL))


def test_plays_a_complete_legal_game(engine):
    board = chess.Board()
    for _ in range(300):
        if board.is_game_over(claim_draw=True):
            break
        choice = engine.choose(board, temperature=1.0)
        assert board.is_legal(choice.move), f"illegal move {choice.move} in {board.fen()}"
        board.push(choice.move)
    assert board.move_stack, "engine did not make any moves"


def test_value_and_confidence_are_in_range(engine):
    for fen in [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "7k/8/8/8/8/8/6q1/7K w - - 0 1",  # in check, one legal move (Kxg2)
    ]:
        choice = engine.choose(chess.Board(fen))
        assert -1.0 <= choice.value <= 1.0
        assert 0.0 < choice.confidence <= 1.0
        assert choice.considered >= 1


def test_forced_move_position(engine):
    board = chess.Board("7k/8/8/8/8/8/6q1/7K w - - 0 1")
    choice = engine.choose(board)
    assert choice.considered == 1
    assert choice.move == chess.Move.from_uci("h1g2")


def test_raises_when_no_legal_moves(engine):
    checkmated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert checkmated.is_checkmate()
    with pytest.raises(ValueError):
        engine.choose(checkmated)


def test_inference_is_fast_enough_for_bullet(engine):
    """A 1+1 game gives roughly 600ms a move; one eval must be a small slice."""
    board = chess.Board()
    engine.choose(board)  # warm up

    start = time.perf_counter()
    reps = 20
    for _ in range(reps):
        engine.choose(board)
    per_move_ms = (time.perf_counter() - start) / reps * 1000

    print(f"\n  {per_move_ms:.1f} ms/move on {SMALL.blocks}x{SMALL.channels}")
    assert per_move_ms < 100, f"{per_move_ms:.1f} ms/move is too slow for bullet"


@pytest.mark.parametrize(
    "remaining,increment,ply",
    [(60_000, 1000, 0), (10_000, 1000, 40), (900, 1000, 80), (200, 0, 100)],
)
def test_time_budget_stays_sane(remaining, increment, ply):
    budget = budget_ms(remaining, increment, ply)
    assert budget >= 0
    assert budget <= max(remaining - 300, 0), "budget must never exceed the usable clock"

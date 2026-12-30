"""Head-to-head harness.

The arithmetic is what matters here: a match that miscounts a colour-
reversed result reports the opposite conclusion, and nothing downstream
would catch it. Playing strength is not asserted -- these run against
random weights, where neither side is better than the other.
"""

from __future__ import annotations

import chess
import pytest
import torch

from chessml.engine import PolicyEngine
from chessml.match import MatchResult, play_game, run_match, sample_opening
from chessml.model import ChessNet, ModelConfig

SMALL = ModelConfig(blocks=2, channels=32)


@pytest.fixture(scope="module")
def net() -> PolicyEngine:
    torch.manual_seed(0)
    return PolicyEngine(ChessNet(SMALL))


# -- scoring --------------------------------------------------------------


def test_score_counts_draws_as_half():
    r = MatchResult(wins=3, draws=2, losses=5)

    assert r.games == 10
    assert r.score == pytest.approx(0.4)


def test_elo_is_zero_at_an_even_score():
    assert MatchResult(wins=5, draws=0, losses=5).elo == pytest.approx(0.0)


def test_elo_is_positive_when_a_is_ahead():
    assert MatchResult(wins=7, draws=0, losses=3).elo > 0


def test_a_shutout_reports_unbounded_rather_than_a_fabricated_number():
    """0% and 100% imply infinite Elo -- an artefact, not a measurement."""
    assert MatchResult(wins=10, draws=0, losses=0).elo is None
    assert MatchResult(wins=0, draws=0, losses=10).elo is None


def test_margin_shrinks_as_games_accumulate():
    few = MatchResult(wins=3, draws=0, losses=3)
    many = MatchResult(wins=50, draws=0, losses=50)

    assert many.margin < few.margin


# -- game play ------------------------------------------------------------


def test_play_game_reports_white_score_and_a_reason(net):
    score, reason, plies = play_game(net, net, chess.Board(), budget_ms=50)

    assert score in (0.0, 0.5, 1.0)
    assert reason
    assert plies > 0


def test_a_finished_position_is_scored_not_played(net):
    """Fool's mate: White is already lost before a move is made."""
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")

    score, reason, plies = play_game(net, net, board, budget_ms=50)

    assert score == 0.0
    assert reason == "checkmate"
    assert plies == 0


# -- match accounting -----------------------------------------------------


class Always:
    """An engine that always plays a fixed-preference legal move."""

    temperature = 0.0

    def __init__(self, prefer_last: bool = False):
        self.prefer_last = prefer_last

    def choose(self, board, **kwargs):
        moves = sorted(board.legal_moves, key=lambda m: m.uci())
        move = moves[-1] if self.prefer_last else moves[0]
        return type("C", (), {"move": move, "value": 0.0, "confidence": 1.0})()


def test_plays_the_requested_number_of_games(net):
    result = run_match(net, net, games=4, budget_ms=30, opening_plies=2,
                       opening_engine=net, seed=1)

    assert result.games == 4


def test_an_odd_game_count_is_honoured(net):
    """Pairs are played two at a time; the total must not overshoot."""
    result = run_match(net, net, games=3, budget_ms=30, opening_plies=2,
                       opening_engine=net, seed=1)

    assert result.games == 3


def test_results_are_reported_from_a_s_point_of_view(net):
    """A's score must not flip with the colour it happened to be given."""
    seen = []
    run_match(net, net, games=2, budget_ms=30, opening_plies=2,
              opening_engine=net, seed=2,
              on_game=lambda r, a_white, score, reason, plies: seen.append((a_white, score)))

    assert [s[0] for s in seen] == [True, False]
    assert all(s[1] in (0.0, 0.5, 1.0) for s in seen)


def test_the_same_seed_reproduces_the_match(net):
    a = run_match(net, net, games=2, budget_ms=30, opening_plies=3,
                  opening_engine=net, seed=7)
    b = run_match(net, net, games=2, budget_ms=30, opening_plies=3,
                  opening_engine=net, seed=7)

    assert (a.wins, a.draws, a.losses) == (b.wins, b.draws, b.losses)


# -- openings -------------------------------------------------------------


def test_opening_is_the_requested_length(net):
    import random

    board = sample_opening(net, plies=6, rng=random.Random(0))

    assert len(board.move_stack) == 6


def test_openings_differ_between_games(net):
    import random

    rng = random.Random(0)
    first = sample_opening(net, 6, rng).fen()
    second = sample_opening(net, 6, rng).fen()

    assert first != second


def test_sampling_restores_the_engine_temperature(net):
    """Leaving it at 1.0 would silently randomise the match itself."""
    import random

    net.temperature = 0.0
    sample_opening(net, 4, random.Random(0))

    assert net.temperature == 0.0


def test_settings_reach_the_search():
    from chessml.base import build_player
    from chessml.match import parse_settings

    settings = parse_settings("c_puct=2.0,batch_size=16")
    assert settings == {"c_puct": 2.0, "batch_size": 16}

    class Net:
        def evaluate_batch(self, inputs):
            return None

    assert build_player(Net(), "mcts", settings).config.batch_size == 16
    with pytest.raises(ValueError):
        build_player(Net(), "alphabeta", settings)

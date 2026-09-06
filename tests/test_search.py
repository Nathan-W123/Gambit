"""Search tests, run against an untrained net.

Deliberately eval-independent: with random weights the value head is
noise, so nothing here asserts positional judgement. What it asserts is
that the search machinery is sound -- forced mates are found regardless of
what the net thinks, legality holds, the budget is respected, and the
pruning knobs do what they claim. Playing strength is a training question,
not a search-correctness one.

Mate tests use generous widths, because the default widths prune on the
policy's ranking and a random policy may rank the mating move last.
"""

from __future__ import annotations

import time

import chess
import pytest
import torch

from chessml.engine import PolicyEngine
from chessml.model import ChessNet, ModelConfig
from chessml.search import MATE_SCORE, MATE_THRESHOLD, SearchEngine

SMALL = ModelConfig(blocks=2, channels=32)
WIDE = (64, 64, 64, 64)  # effectively unpruned, for forced-mate positions


@pytest.fixture(scope="module")
def policy() -> PolicyEngine:
    torch.manual_seed(0)
    return PolicyEngine(ChessNet(SMALL))


@pytest.fixture()
def wide(policy) -> SearchEngine:
    return SearchEngine(policy, widths=WIDE, max_depth=4, default_budget_ms=10_000)


def test_finds_mate_in_one(wide):
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")

    result = wide.search(board, budget_ms=5_000)

    assert result.move == board.parse_san("Qxf7#")
    assert result.is_mate and result.mate_in == 1
    assert result.score == pytest.approx(MATE_SCORE - 1)


def test_finds_a_forced_mate_in_two(wide):
    """King-and-rook mate needing three plies. Both 1.Kg6 and 1.Kf7 force
    it (each leaves Black a single legal reply that is then mated), so the
    test checks the line delivers mate rather than naming the move."""
    board = chess.Board("7k/8/5K2/8/8/8/8/R7 w - - 0 1")

    result = wide.search(board, budget_ms=20_000)

    assert result.is_mate and result.mate_in == 2
    line = board.copy()
    for move in result.pv:
        assert line.is_legal(move)
        line.push(move)
    assert line.is_checkmate()


def test_avoids_moves_that_allow_mate_in_one(wide):
    """Black threatens a back-rank mate that only some white moves permit.
    A one-ply engine cannot see the reply at all; search must, and this is
    eval-independent because the refutation is mate rather than material.

    Four of the twenty legal moves lose: Kh1 and Ra1 (1...Qxa1#), and
    either f-pawn push, which unguards f2 -- after 1.f3 Qxe1# the queen
    covers f2 diagonally from e1.
    """
    board = chess.Board("6k1/5pp1/8/q7/8/8/5PPP/4R1K1 w - - 0 1")
    losing = {"g1h1", "e1a1", "f2f3", "f2f4"}

    result = wide.search(board, budget_ms=20_000)

    assert result.move.uci() not in losing, f"walked into mate with {result.move.uci()}"
    assert result.score > -MATE_THRESHOLD


def test_returns_only_legal_moves_across_a_whole_game(policy):
    engine = SearchEngine(policy, max_depth=3, default_budget_ms=50)
    board = chess.Board()

    for _ in range(40):
        if board.is_game_over(claim_draw=True):
            break
        result = engine.search(board)
        assert board.is_legal(result.move), f"illegal {result.move} in {board.fen()}"
        board.push(result.move)

    assert board.move_stack


def test_raises_when_no_legal_moves(wide):
    checkmated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    with pytest.raises(ValueError):
        wide.search(checkmated)


def test_respects_the_time_budget(policy):
    """Depth 1 always completes, so the floor is one frontier batch; past
    that, deeper iterations must be abandoned rather than finished."""
    engine = SearchEngine(policy, widths=(20, 20, 20, 20), max_depth=8)
    board = chess.Board()

    start = time.perf_counter()
    result = engine.search(board, budget_ms=150)
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert board.is_legal(result.move)
    assert elapsed_ms < 1500, f"{elapsed_ms:.0f}ms overran a 150ms budget badly"


def test_deeper_budget_searches_deeper(policy):
    engine = SearchEngine(policy, widths=(6, 4, 3, 2), max_depth=5)
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")

    shallow = engine.search(board, budget_ms=1)
    deep = engine.search(board, budget_ms=5_000)

    assert shallow.depth >= 1  # depth 1 always completes
    assert deep.depth > shallow.depth
    assert deep.nodes > shallow.nodes


def test_widths_bound_the_branching(policy):
    """The whole point of policy-guided pruning: node count tracks widths,
    not the legal move count."""
    board = chess.Board()
    narrow = SearchEngine(policy, widths=(2, 2), max_depth=2, default_budget_ms=10_000)
    broad = SearchEngine(policy, widths=(12, 12), max_depth=2, default_budget_ms=10_000)

    narrow_result = narrow.search(board)
    broad_result = broad.search(board)

    assert narrow_result.nodes < broad_result.nodes
    assert narrow_result.nodes <= 2 + 2 * 2 + 1  # root + its children, generously


def test_evaluation_cache_survives_across_searches(policy):
    engine = SearchEngine(policy, widths=(4, 3, 2), max_depth=3, default_budget_ms=10_000)
    board = chess.Board()

    first = engine.search(board)
    second = engine.search(board)

    assert second.evaluations < first.evaluations
    assert second.move == first.move


def test_choose_is_a_drop_in_for_the_policy_engine(policy):
    """Both bots call choose(board, temperature=...) without knowing which
    engine they hold."""
    engine = SearchEngine(policy, widths=(4, 3), max_depth=2, default_budget_ms=200)
    board = chess.Board()

    choice = engine.choose(board, temperature=0.0)

    assert board.is_legal(choice.move)
    assert -1.0 <= choice.value <= 1.0
    assert 0.0 <= choice.confidence <= 1.0
    assert choice.considered == board.legal_moves.count()


def test_mate_scores_prefer_the_faster_mate(wide):
    """Mate in 1 must outscore mate in 2 from the same position, or the
    search would dawdle in won positions."""
    board = chess.Board("6k1/8/6K1/8/8/8/8/R7 w - - 0 1")

    result = wide.search(board, budget_ms=20_000)

    assert result.is_mate and result.mate_in == 1
    assert result.score > MATE_THRESHOLD


def test_batched_frontier_matches_unbatched_evaluation(policy):
    """The depth-1 batch path must agree with evaluating positions singly --
    batchnorm in eval mode makes this safe, and this is the test that says
    so out loud."""
    board = chess.Board()
    boards, singles = [], []
    for move in list(board.legal_moves)[:8]:
        board.push(move)
        boards.append(board.copy())
        singles.append(policy.evaluate(board)[1])
        board.pop()

    _, batched = policy.evaluate_many(boards)

    assert batched == pytest.approx(singles, abs=1e-4)


# -- cache coherence ------------------------------------------------------
#
# The two evaluation caches are keyed by the same zobrist hash and read as
# a pair. They used to be evicted separately, so the smaller one could be
# flushed while the other kept its entries -- and the next paired read did
# an unguarded lookup into the flushed dict. Live, that raised
# KeyError(<hash>), killed the game thread, and lost the game on time.


def test_recomputes_rather_than_raising_when_the_caches_diverge(policy):
    engine = SearchEngine(policy, warmup=False)
    board = chess.Board()
    moves = list(board.legal_moves)
    engine._priors_and_value(board, moves)
    engine._values.clear()  # exactly the state the old eviction produced

    priors, value = engine._priors_and_value(board, moves)

    assert len(priors) == len(moves)
    assert isinstance(value, float)


def test_every_cached_prior_keeps_its_value(policy):
    """The invariant the crash violated, driven through the real path."""
    engine = SearchEngine(policy, cache_size=4, warmup=False)
    board = chess.Board()
    engine._priors_and_value(board, list(board.legal_moves))
    for move in list(board.legal_moves)[:12]:
        child = board.copy()
        child.push(move)
        engine._value_of(child)

    assert set(engine._priors) <= set(engine._values)


def test_a_cache_smaller_than_the_tree_does_not_break_a_search(policy):
    """End-to-end: eviction must fire mid-search without killing it."""
    engine = SearchEngine(policy, widths=(6, 4, 3), max_depth=3, cache_size=8, warmup=False)
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")

    result = engine.search(board, budget_ms=3_000)

    assert result.move in board.legal_moves

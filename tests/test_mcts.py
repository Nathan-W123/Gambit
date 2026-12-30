"""MCTS tests against an untrained net.

Same discipline as the alpha-beta tests: with random weights the value
head is noise, so nothing here asserts positional judgement. What is
testable is that the search machinery is sound -- forced results are
found, the tree obeys PUCT's accounting, visit counts are a usable
training target, and the budget is respected.
"""

from __future__ import annotations

import random
import zlib

import chess
import numpy as np
import pytest
import torch

from chessml.base import NetEngine
from chessml.encoding import position_key
from chessml.engine import PolicyEngine
from chessml.mcts import EvalCache, MCTSConfig, MCTSEngine, Node, _history, _repeats, terminal_value
from chessml.model import ChessNet, ModelConfig

SMALL = ModelConfig(blocks=2, channels=32)


@pytest.fixture(scope="module")
def policy() -> PolicyEngine:
    torch.manual_seed(0)
    return PolicyEngine(ChessNet(SMALL))


@pytest.fixture()
def engine(policy) -> MCTSEngine:
    return MCTSEngine(policy, MCTSConfig(simulations=160))


def test_finds_mate_in_one(engine):
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")

    result = engine.search(board, simulations=400)

    assert result.move == board.parse_san("Qxf7#")


def test_forced_move_is_the_only_move(engine):
    board = chess.Board("7k/8/8/8/8/8/6q1/7K w - - 0 1")

    result = engine.search(board, simulations=32)

    assert result.move == chess.Move.from_uci("h1g2")
    assert len(result.visits) == 1


def test_avoids_a_move_that_allows_mate_in_one(engine):
    """Eval-independent: the refutation is mate, not material. Same
    position the alpha-beta tests use."""
    board = chess.Board("6k1/5pp1/8/q7/8/8/5PPP/4R1K1 w - - 0 1")
    losing = {"g1h1", "e1a1", "f2f3", "f2f4"}

    result = engine.search(board, simulations=600)

    assert result.move.uci() not in losing


def test_visit_counts_are_a_usable_policy_target(engine):
    board = chess.Board()

    result = engine.search(board, simulations=160)
    moves, probs = result.policy(temperature=1.0)

    assert len(moves) == board.legal_moves.count()
    assert probs.sum() == pytest.approx(1.0)
    assert (probs >= 0).all()
    total = sum(result.visits.values())
    assert probs == pytest.approx([result.visits[m] / total for m in moves])


def test_visits_concentrate_where_there_is_something_to_find(engine):
    """With random weights the value head is noise and a flat distribution
    over a quiet position is the *correct* answer -- there is no signal to
    concentrate on. A forced mate is signal no evaluation can miss, so this
    is where concentration is meaningful to assert."""
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    mate = board.parse_san("Qxf7#")

    result = engine.search(board, simulations=300)
    moves, probs = result.policy(temperature=1.0)

    share = probs[moves.index(mate)]
    assert share > 3.0 / len(moves), f"mate took only {share:.1%} of visits"


def test_zero_temperature_collapses_onto_the_best_move(engine):
    board = chess.Board()

    result = engine.search(board, simulations=120)
    moves, probs = result.policy(temperature=0.0)

    assert probs.sum() == pytest.approx(1.0)
    assert probs.max() == pytest.approx(1.0)
    assert moves[int(probs.argmax())] == result.move


def test_visits_are_conserved(engine):
    """Every simulation past the first descends exactly one root child, so
    the counts must add up. Mis-accounting here silently corrupts both the
    search and the training target it produces."""
    board = chess.Board()

    result = engine.search(board, simulations=150)

    assert sum(result.visits.values()) == result.simulations


def test_more_simulations_sharpen_the_distribution(engine):
    """Measured on a forced mate, because that is real signal. From a quiet
    position a random net has none, and flat is then the right answer."""
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")

    few = engine.search(board, simulations=100).policy()[1]
    many = engine.search(board, simulations=800).policy()[1]

    assert many.max() > few.max()


def test_root_value_reports_a_win(engine):
    """The root's value once stayed at exactly 0 whatever the search found,
    which silently disabled resignation in self-play."""
    mate = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")

    result = engine.search(mate, simulations=400)

    assert result.value == 1.0


def test_root_value_is_the_average_of_what_was_seen(policy):
    engine = MCTSEngine(policy, MCTSConfig(simulations=64))

    class Losing:
        def evaluate_batch(self, inputs):
            logits = np.zeros((len(inputs), 4672), dtype=np.float32)
            return logits, np.full(len(inputs), -0.5, dtype=np.float32)

    engine.policy = Losing()
    # Every child is bad for the opponent (+0.5 for us) and the root's own
    # evaluation says -0.5; depth-one visits must pull the value upward.
    result = engine.search(chess.Board(), simulations=16)
    assert -0.5 < result.value <= 0.5


def test_a_budget_is_not_capped_by_the_default_simulations(policy):
    engine = MCTSEngine(policy, MCTSConfig(simulations=8))

    result = engine.search(chess.Board(), budget_ms=300)

    assert result.simulations > 8


@pytest.mark.parametrize("batch_size", [1, 4, 32])
def test_batching_leaves_no_virtual_loss_behind(policy, batch_size):
    engine = MCTSEngine(policy, MCTSConfig(batch_size=batch_size))

    result = engine.search(chess.Board(), simulations=200, reuse=True)

    assert sum(result.visits.values()) == result.simulations == 200

    def check(node):
        assert not node.pending
        if not node.expanded:
            return
        for n, w, child in zip(node.edge_n, node.edge_w, node.children):
            assert abs(w) <= n + 1e-9
            if child is not None and child.expanded and child.proven is None:
                # An edge's visits are the child's own evaluation plus every
                # visit passed further down.
                assert n == child.visits + 1
                assert w == pytest.approx(-(child.edge_w.sum() + child.value))
                check(child)

    check(engine._root)


def test_tree_is_reused_only_when_the_game_follows_on(policy):
    engine = MCTSEngine(policy)
    board = chess.Board()
    first = engine.search(board, simulations=200, reuse=True)
    board.push(first.move)
    reply = max(engine._reused_root(board).children, key=lambda c: c.visits if c else -1)
    node = engine._reused_root(board)
    board.push(node.moves[node.children.index(reply)])

    kept = engine._reused_root(board)
    assert kept is reply and kept.visits > 0

    second = engine.search(board, simulations=50, reuse=True)
    assert sum(second.visits.values()) == kept.visits > 50 - 1
    assert engine._reused_root(chess.Board("8/8/8/4k3/8/4K3/4P3/8 w - - 0 1")) is None
    assert engine._reused_root(chess.Board()) is None  # a new game


def test_black_finds_mate_too(engine):
    board = chess.Board("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1")

    result = engine.search(board, simulations=400)

    assert result.move == chess.Move.from_uci("a8a1")
    assert result.value == 1.0


def test_respects_a_time_budget(policy):
    engine = MCTSEngine(policy, MCTSConfig(simulations=100_000))
    board = chess.Board()

    result = engine.search(board, budget_ms=200)

    assert result.simulations < 100_000
    assert result.elapsed_ms < 2_000
    assert board.is_legal(result.move)


def test_root_noise_changes_the_search(policy):
    """Without noise self-play replays one game forever; the priors must
    actually move when it is switched on."""
    engine = MCTSEngine(policy, MCTSConfig(simulations=120, dirichlet_weight=0.9))
    board = chess.Board()

    np.random.seed(0)
    a = engine.search(board, add_noise=True).policy()[1]
    np.random.seed(7)
    b = engine.search(board, add_noise=True).policy()[1]

    assert not np.allclose(a, b)


def test_noiseless_search_is_deterministic(engine):
    board = chess.Board()

    a = engine.search(board, simulations=100)
    b = engine.search(board, simulations=100)

    assert a.move == b.move
    assert a.visits == b.visits


def test_choose_is_a_drop_in_for_the_policy_engine(engine):
    board = chess.Board()

    choice = engine.choose(board)

    assert board.is_legal(choice.move)
    assert -1.0 <= choice.value <= 1.0
    assert 0.0 <= choice.confidence <= 1.0
    assert choice.considered == board.legal_moves.count()


def test_raises_without_legal_moves(engine):
    checkmated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    with pytest.raises(ValueError):
        engine.search(checkmated)


@pytest.mark.parametrize(
    "fen,expected",
    [
        ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", -1.0),  # mated
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 0.0),  # stalemate
        ("7k/8/6K1/8/8/8/8/8 w - - 0 1", 0.0),  # bare kings
        (chess.STARTING_FEN, None),
    ],
)
def test_terminal_values(fen, expected):
    assert terminal_value(chess.Board(fen)) == expected


def test_plays_a_complete_legal_game(policy):
    engine = MCTSEngine(policy, MCTSConfig(simulations=24))
    board = chess.Board()

    for _ in range(40):
        if board.is_game_over(claim_draw=True):
            break
        move = engine.search(board).move
        assert board.is_legal(move)
        board.push(move)

    assert board.move_stack


class HashNet(NetEngine):
    """Instant, and a pure function of the encoded position."""

    def __init__(self):
        super().__init__()
        rng = np.random.default_rng(0)
        self.logits = rng.normal(size=(64, 4672)).astype(np.float32)
        self.seen = 0

    def _forward(self, inputs):
        self.seen += len(inputs)
        hashes = [zlib.crc32(x.tobytes()) for x in inputs]
        values = np.array([(h >> 8) % 1000 / 1000 - 0.5 for h in hashes], dtype=np.float32)
        return self.logits[[h % 64 for h in hashes]], values


CACHE_FENS = [
    chess.STARTING_FEN,
    "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1",
    "6k1/5pp1/8/q7/8/8/5PPP/4R1K1 w - - 0 1",
    "4k3/8/4K3/4R3/8/8/8/8 w - - 90 80",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
]


@pytest.mark.parametrize("batch_size", [1, 8])
def test_the_cache_saves_net_calls_without_changing_the_search(batch_size):
    nets = [HashNet(), HashNet()]
    plain, cached = [
        MCTSEngine(net, MCTSConfig(batch_size=batch_size, cache_size=size))
        for net, size in zip(nets, (0, 20_000))
    ]
    for fen in CACHE_FENS * 2:
        a = plain.search(chess.Board(fen), simulations=300)
        b = cached.search(chess.Board(fen), simulations=300)
        assert (a.move, a.visits, a.value, a.simulations) == (b.move, b.visits, b.value, b.simulations)
    # The second pass over the same positions costs nothing at all.
    assert nets[1].seen <= nets[0].seen / 2


def test_the_cache_is_bounded_and_keeps_what_is_used():
    cache = EvalCache(10)
    for i in range(100):
        cache.put(i, (i,))
        assert cache.get(0) == (0,)
        assert len(cache.young) + len(cache.old) <= 10
    assert cache.get(50) is None


def test_the_cache_does_not_outlive_its_net():
    engine = MCTSEngine(HashNet())
    engine.search(chess.Board(), simulations=50)
    engine.policy = HashNet()

    engine.search(chess.Board(), simulations=50)

    assert engine.policy.seen > 0


def test_selection_follows_the_puct_formula():
    """`_select` keeps running sums and skips most unvisited edges; compare
    it with the formula written out in full."""
    engine = MCTSEngine(HashNet(), MCTSConfig(batch_size=4))
    engine.search(chess.Board(), simulations=600, reuse=True)

    def check(node):
        if node.n is None:
            return 0
        n, w, total = node.edge_n, node.edge_w, node.edge_n.sum()
        fpu = (w.sum() + node.value) / (total + 1) - 0.3 * np.sqrt(node.prior[n > 0].sum())
        q = np.where(n > 0, w / np.maximum(n, 1), fpu)
        score = q + 1.5 * node.prior * np.sqrt(max(total, 1)) / (1 + n)
        assert node.total == total
        assert engine._select(node) == score.argmax()
        return 1 + sum(check(c) for c in node.children if c is not None)

    assert check(engine._root) > 100


def test_repetitions_match_python_chess():
    """Shuffling pieces, so that lines repeat both themselves and the game
    before them."""
    rng = random.Random(2)
    repeated = 0
    for fen in ["4k2r/8/8/8/8/8/8/R3K3 w Qk - 0 1", "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1"] * 60:
        board = chess.Board(fen)
        split, path = rng.randrange(6), []
        for ply in range(14):
            if ply == split:
                history = _history(board)
            if ply >= split:
                key = position_key(board)
                expected = board.is_repetition(2)
                if path:
                    assert _repeats(key, path, history) == expected, board.move_stack
                repeated += expected
                node = Node()
                node.key, node.moves = key, list(board.legal_moves)
                path.append((node, 0))
            quiet = [m for m in board.legal_moves if board.piece_type_at(m.from_square) != chess.PAWN]
            back = [m for m in quiet if len(board.move_stack) > 1
                    and (m.to_square, m.from_square)
                    == (board.move_stack[-2].from_square, board.move_stack[-2].to_square)]
            if not quiet:
                break
            board.push(rng.choice(back if back and rng.random() < 0.7 else quiet))
    assert repeated > 50

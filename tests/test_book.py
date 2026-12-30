"""Opening book and tablebase move choice, and the book builder.

The tablebase is a stub: a function from position to DTZ. That keeps the
tests off the network and makes the 50-move edge cases easy to state.
"""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import chess
import chess.polyglot
import pytest

from chessml.base import MoveChoice
from chessml.book import BookPlayer, with_book

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import build_book  # noqa: E402


class Inner:
    """Plays a fixed move and records what it was asked."""

    def __init__(self, move: str | None = None, timed: bool = True):
        self.move, self.timed, self.calls = move, timed, []

    def choose(self, board, **kwargs):
        self.calls.append(kwargs)
        move = chess.Move.from_uci(self.move) if self.move else next(iter(board.legal_moves))
        return MoveChoice(move, 0.0, 1.0, 1)


class Tables:
    """DTZ for the side to move, by the move that led to the position."""

    def __init__(self, dtz: dict[str, int], default: int | None = 0):
        self.dtz, self.default = dtz, default

    def probe_dtz(self, board):
        value = self.dtz.get(board.peek().uci(), self.default)
        if value is None:
            raise KeyError("missing table")
        return value


def pgn(moves: str, result: str = "1-0", elo: int = 2500, extra: str = "") -> str:
    return (
        f'[WhiteElo "{elo}"]\n[BlackElo "{elo}"]\n[Result "{result}"]\n{extra}\n'
        f"{moves} {result}\n\n"
    )


def build(tmp_path, text: str, *args: str) -> Path:
    games = tmp_path / "games"
    games.mkdir()
    (games / "a.pgn").write_text(text)
    out = tmp_path / "book.bin"
    build_book.main([str(games), str(out), *args])
    return out


def write_entries(path: Path, entries) -> Path:
    path.write_bytes(b"".join(chess.polyglot.ENTRY_STRUCT.pack(*e, 0) for e in sorted(entries)))
    return path


# -- building -------------------------------------------------------------


def test_built_book_round_trips_through_polyglot(tmp_path):
    text = pgn("1. e4 e5 2. Nf3") * 3 + pgn("1. d4 d5", "1/2-1/2") * 2 + pgn("1. c4 c5")
    book = build(tmp_path, text, "--min-count", "2")

    with chess.polyglot.open_reader(book) as reader:
        weights = {e.move.uci(): e.weight for e in reader.find_all(chess.Board())}
        keys = [e.key for e in reader]

    assert weights == {"e2e4": 6, "d2d4": 2}  # c4 was played only once
    assert keys == sorted(keys)


def test_points_are_counted_for_the_side_that_moved(tmp_path):
    text = pgn("1. e4 c5", "0-1") * 2 + pgn("1. e4 e5", "1-0") * 2
    book = build(tmp_path, text, "--min-count", "2")

    after_e4 = chess.Board()
    after_e4.push_uci("e2e4")
    with chess.polyglot.open_reader(book) as reader:
        # e5 never scored a point, so it is not in the book at all.
        assert [(e.move.uci(), e.weight) for e in reader.find_all(after_e4)] == [("c7c5", 4)]


def test_castling_and_promotion_encoding():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    short, long_ = chess.Move.from_uci("e1g1"), chess.Move.from_uci("e1c1")
    assert build_book.encode_move(board, short) == chess.E1 << 6 | chess.H1
    assert build_book.encode_move(board, long_) == chess.E1 << 6 | chess.A1

    pawn = chess.Board("8/P7/8/8/8/8/8/K1k5 w - - 0 1")
    queen = build_book.encode_move(pawn, chess.Move.from_uci("a7a8q"))
    assert queen == 4 << 12 | chess.A7 << 6 | chess.A8


def test_castling_reads_back_as_a_normal_move(tmp_path):
    line = "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6"
    book = build(tmp_path, pgn(line), "--min-count", "1")
    board = chess.Board()
    for san in "e4 e5 Nf3 Nc6 Bc4 Bc5".split():
        board.push_san(san)

    assert with_book(Inner(), book).choose(board).move == chess.Move.from_uci("e1g1")


def test_weak_short_and_odd_games_are_filtered(tmp_path):
    fen = '[SetUp "1"]\n[FEN "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"]\n'
    text = (
        pgn("1. e4 e5 2. Nf3")
        + pgn("1. d4", elo=2000)
        + pgn("1. e3", extra=fen)
        + pgn("1. c4", extra='[Variant "Atomic"]\n')
    )
    book = build(tmp_path, text, "--min-count", "1", "--plies", "1")

    with chess.polyglot.open_reader(book) as reader:
        assert [e.move.uci() for e in reader] == ["e2e4"]


def test_large_counts_are_scaled_into_sixteen_bits(tmp_path):
    book = tmp_path / "book.bin"
    points = {(1, 10): 200_000, (1, 11): 100_000, (1, 12): 1}
    build_book.write_book(book, dict.fromkeys(points, 9), points, min_count=5)

    with chess.polyglot.open_reader(book) as reader:
        assert [e.weight for e in reader] == [65535, 32767, 1]


# -- playing from the book ------------------------------------------------


@pytest.fixture
def small_book(tmp_path) -> Path:
    key = chess.polyglot.zobrist_hash(chess.Board())
    entries = [
        (key, chess.E2 << 6 | chess.E4, 3),
        (key, chess.D2 << 6 | chess.D4, 1),
    ]
    return write_entries(tmp_path / "small.bin", entries)


def test_no_paths_means_no_wrapper():
    inner = Inner()
    assert with_book(inner) is inner


def test_book_moves_do_not_consult_the_player(small_book):
    inner = Inner()
    player = with_book(inner, small_book, rng=random.Random(0))
    picks = [player.choose(chess.Board(), budget_ms=5).move.uci() for _ in range(200)]

    assert not inner.calls
    assert set(picks) == {"e2e4", "d2d4"}
    assert 120 < picks.count("e2e4") < 180  # three to one, by weight


def test_best_always_plays_the_top_move(small_book):
    player = with_book(Inner(), small_book, best=True)
    assert {player.choose(chess.Board()).move.uci() for _ in range(20)} == {"e2e4"}


@pytest.mark.parametrize("timed, expected", [(True, {"budget_ms": 50}), (False, {})])
def test_out_of_book_asks_the_player_with_the_budget_it_takes(small_book, timed, expected):
    inner = Inner("g8f6", timed)
    board = chess.Board()
    board.push_uci("e2e4")

    assert with_book(inner, small_book).choose(board, budget_ms=50).move.uci() == "g8f6"
    assert inner.calls == [expected]


def test_a_book_move_that_allows_a_threefold_is_skipped(tmp_path):
    board = chess.Board()
    for uci in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6".split():
        board.push_uci(uci)
    entry = (chess.polyglot.zobrist_hash(board), chess.F3 << 6 | chess.G1, 1)
    player = with_book(Inner("d2d4"), write_entries(tmp_path / "b.bin", [entry]))

    assert player.choose(board).move.uci() == "d2d4"  # ...Ng8 would repeat


# -- tablebases -----------------------------------------------------------

KRK = "8/8/8/4k3/8/8/8/R3K3 w - - {clock} 60"


def play(fen: str, tables: Tables, inner: Inner | None = None, **kwargs) -> str:
    board = chess.Board(fen)
    choice = BookPlayer(inner or Inner(), tables=tables, **kwargs).choose(board)
    assert board.fen() == chess.Board(fen).fen()  # probing leaves the board alone
    return choice.move.uci()


def test_a_win_takes_the_fastest_progress():
    # The tables answer for the opponent, so a loss for them is our win.
    assert play(KRK.format(clock=0), Tables({"a1a4": -20, "a1b1": -12, "a1a8": -30})) == "a1b1"


def test_checkmate_beats_everything_without_a_probe():
    fen = "7k/8/6K1/8/8/8/8/R7 w - - 0 1"
    assert play(fen, Tables({"a1a8": 0}, default=-1)) == "a1a8"


def test_a_win_too_slow_for_the_fifty_move_rule_loses_to_a_capture_that_resets_it():
    # Taking the pawn leads to a slower win, but starts the count again.
    fen = "8/8/8/4k3/8/8/p7/R3K3 w - - 80 90"
    assert play(fen, Tables({"a1a2": -40, "a1b1": -25})) == "a1a2"


def test_promotion_picks_the_piece_that_wins_soonest():
    fen = "8/P7/8/8/8/2k5/8/K7 w - - 0 1"
    tables = Tables({"a7a8r": -30, "a7a8q": -18, "a1b1": -3})
    assert play(fen, tables) == "a7a8q"


def test_a_lost_position_holds_out_and_prefers_the_fifty_move_draw():
    fen = KRK.format(clock=70).replace(" w ", " b ")
    assert play(fen, Tables({"e5d5": 10, "e5e4": 14}, default=5)) == "e5e4"
    assert play(fen, Tables({"e5d5": 10, "e5e4": 0}, default=14)) == "e5e4"


def test_in_a_draw_the_player_chooses_unless_it_would_lose():
    tables = Tables({"a1a5": 8})
    assert play(KRK.format(clock=0), tables, Inner("a1a7")) == "a1a7"
    assert play(KRK.format(clock=0), tables, Inner("a1a5")) != "a1a5"


@pytest.mark.parametrize(
    "fen, kwargs",
    [
        (KRK.format(clock=0), {}),  # one of the tables needed is missing
        (KRK.format(clock=0), {"max_pieces": 2}),
        (KRK.format(clock=0).replace(" - ", " Q "), {}),  # castling is not in tables
    ],
)
def test_the_player_decides_when_tables_cannot(fen, kwargs):
    tables = Tables({"a1b1": -12}, default=None if not kwargs else -20)
    assert play(fen, tables, Inner("a1a7"), **kwargs) == "a1a7"


def test_an_empty_table_directory_plays_on(tmp_path, capsys):
    player = with_book(Inner("a1a7"), syzygy=tmp_path)

    assert player.choose(chess.Board(KRK.format(clock=0))).move.uci() == "a1a7"
    assert "no syzygy tables" in capsys.readouterr().err


def test_stays_free_of_torch():
    script = "import sys, chessml.book, chessml.bot.lichess; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr

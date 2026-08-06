"""Move-detection-from-placement tests -- pure python-chess, no pixels.

`match_move` is what recovers castling/en-passant/promotion from a bare
before/after piece placement (see reader.py's docstring for why); these
tests exercise that against real python-chess boards.
"""

from __future__ import annotations

import chess
import pytest

from chessml.vision.reader import ScreenBoardReader, board_placement, match_move, match_moves


class ScriptedReader(ScreenBoardReader):
    """Feeds wait_for_moves a fixed sequence of raw boards (last one repeats)."""

    def __init__(self, frames):
        super().__init__(region=None, templates=None, capture=None, verbose=False)
        self._frames = list(frames)

    def raw_board(self):
        return self._frames.pop(0) if len(self._frames) > 1 else self._frames[0]


def _placement_after(*sans: str) -> dict:
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board_placement(board)


def test_wait_for_moves_ignores_transient_frames():
    """A single mid-animation frame can look like a legal move (a piece
    passing over a square it could have stopped on) -- only a placement
    seen on two consecutive polls may be trusted."""
    reader = ScriptedReader([
        _placement_after("e3"),  # transient: pawn glimpsed mid-glide at e3
        _placement_after("e4"),  # the real move, from here on
    ])
    moves = reader.wait_for_moves(chess.Board(), timeout_s=2, poll_s=0.01)
    assert [m.uci() for m in moves] == ["e2e4"]


def test_wait_for_moves_times_out_on_stable_garbage():
    junk = _placement_after()
    junk[chess.E4] = "q"  # no legal move puts a black queen there
    reader = ScriptedReader([junk])
    with pytest.raises(TimeoutError):
        reader.wait_for_moves(chess.Board(), timeout_s=0.1, poll_s=0.01)


def test_matches_a_two_ply_sequence_when_the_opponent_was_fast():
    """The screen can be two plies ahead of the tracked board: our move
    landed and a bullet opponent replied inside one polling interval."""
    prior = chess.Board()
    after = chess.Board()
    after.push_san("e4")
    after.push_san("c5")

    assert match_moves(prior, board_placement(after), max_plies=1) is None
    seq = match_moves(prior, board_placement(after), max_plies=2)
    assert [m.uci() for m in seq] == ["e2e4", "c7c5"]


def test_matches_a_quiet_move():
    prior = chess.Board()
    after = chess.Board()
    after.push_san("e4")

    assert match_move(prior, board_placement(after)) == chess.Move.from_uci("e2e4")


def test_matches_castling():
    prior = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    after = prior.copy()
    after.push_san("O-O")

    assert match_move(prior, board_placement(after)) == prior.parse_san("O-O")


def test_matches_en_passant():
    prior = chess.Board()
    for san in ["e4", "a6", "e5", "d5"]:
        prior.push_san(san)
    after = prior.copy()
    after.push_san("exd6")

    move = match_move(prior, board_placement(after))
    assert move.uci() == "e5d6"
    assert prior.is_en_passant(move)


def test_disambiguates_promotion_piece_from_the_visible_piece():
    prior = chess.Board("8/P7/8/8/8/8/8/k1K5 w - - 0 1")

    for san in ["a8=Q", "a8=N"]:
        after = prior.copy()
        expected = after.parse_san(san)
        after.push(expected)
        assert match_move(prior, board_placement(after)) == expected


def test_returns_none_for_a_placement_matching_no_legal_move():
    prior = chess.Board()
    bogus = board_placement(prior)
    bogus[chess.E4] = "Q"  # a queen appearing out of nowhere is not a legal move

    assert match_move(prior, bogus) is None


def test_tolerates_one_decorated_square_when_unambiguous():
    """The canonical case: a checking move makes the site draw a glow under
    the enemy king, and that square misreads. The move must still be
    recognised when it is the only legal explanation of the rest."""
    prior = chess.Board()
    for san in ["e4", "e6", "d4", "d6", "Nc3", "b5"]:
        prior.push_san(san)
    after = prior.copy()
    after.push_san("Bxb5+")

    raw = board_placement(after)
    raw[chess.E8] = None  # checked king misread under the glow

    assert match_moves(prior, raw, max_plies=2) == [prior.parse_san("Bxb5+")]


def test_rejects_a_mismatch_that_fits_two_moves_equally():
    """If tolerating one bad square leaves two candidate moves equally
    plausible, guessing would desync the game -- reject instead."""
    prior = chess.Board()
    raw = board_placement(prior)
    # Erase the b1 knight only: both Na3 and Nc3 explain "b1 emptied" with
    # one mismatched square each (their differing landing square).
    raw[chess.B1] = None

    assert match_moves(prior, raw, max_plies=1) is None


def test_prefer_breaks_a_misread_destination_tie():
    """The caller knows which move it just played. When the destination
    square misreads (a faint piece), every landing square of the moved
    piece ties -- as happened live with Nf3/Ne2/Nh3 -- and the intended
    move resolves it."""
    prior = chess.Board()
    for san in ["e4", "b6", "d4", "Bb7", "Nc3", "g6"]:
        prior.push_san(san)
    nf3 = prior.parse_san("Nf3")
    raw = board_placement(prior)
    raw[chess.G1] = None  # knight left g1, but its destination reads empty

    assert match_moves(prior, raw, max_plies=1) is None
    assert match_moves(prior, raw, max_plies=1, prefer=nf3) == [nf3]


def test_prefer_anchors_a_two_square_misread():
    """The live ply-18 stall: after Bxa6, the landed bishop read as empty
    AND the king on e7 misread as a knight -- two bad squares. With the
    played move anchoring it, the unique best fit is still accepted; with
    no anchor it must not be."""
    prior = chess.Board()
    for san in ["e4", "e6", "d4", "d5", "Nc3", "c6", "e5", "g5", "f4", "Qe7",
                "fxg5", "c5", "h4", "Qd8", "Nf3", "Na6", "Bb5+", "Ke7"]:
        prior.push_san(san)
    bxa6 = prior.parse_san("Bxa6")
    after = prior.copy()
    after.push(bxa6)
    raw = board_placement(after)
    raw[chess.A6] = None  # the landed bishop reads empty
    raw[chess.E7] = "n"  # the king misreads as a knight

    assert match_moves(prior, raw, max_plies=1, max_mismatches=2) is None
    assert match_moves(prior, raw, max_plies=1, max_mismatches=2, prefer=bxa6) == [bxa6]


def test_prefer_resolves_the_two_ply_variant_too():
    """Same misread destination, but the opponent has already replied."""
    prior = chess.Board()
    for san in ["e4", "b6", "d4", "Bb7", "Nc3", "g6"]:
        prior.push_san(san)
    nf3 = prior.parse_san("Nf3")
    after = prior.copy()
    after.push(nf3)
    bg7 = after.parse_san("Bg7")
    after.push(bg7)
    raw = board_placement(after)
    raw[chess.F3] = None  # our knight's destination still unreadable

    assert match_moves(prior, raw, max_plies=2, prefer=nf3) == [nf3, bg7]

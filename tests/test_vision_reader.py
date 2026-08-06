"""Move-detection-from-placement tests -- pure python-chess, no pixels.

`match_move` is what recovers castling/en-passant/promotion from a bare
before/after piece placement (see reader.py's docstring for why); these
tests exercise that against real python-chess boards.
"""

from __future__ import annotations

import chess

from chessml.vision.reader import board_placement, match_move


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

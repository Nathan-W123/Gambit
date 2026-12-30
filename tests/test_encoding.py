"""Encoding tests.

Everything downstream depends on move_to_index / index_to_move being exact
inverses, so these lean on random self-play to cover promotions, castling, en
passant and knight moves rather than hand-picking cases.
"""

from __future__ import annotations

import random

import chess
import numpy as np
import pytest

from chessml.encoding import (
    INPUT_PLANES,
    N_BINARY_PLANES,
    POLICY_SIZE,
    encode_planes,
    encode_keys,
    encode_position,
    index_to_move,
    legal_move_indices,
    legal_moves_and_indices,
    move_to_index,
    position_key,
    pack_planes,
    unpack_planes,
)


def random_positions(n_games: int = 40, seed: int = 0):
    """Play random games, yielding every position visited."""
    rng = random.Random(seed)
    for _ in range(n_games):
        board = chess.Board()
        while not board.is_game_over() and board.fullmove_number < 120:
            yield board.copy()
            board.push(rng.choice(list(board.legal_moves)))


def test_move_index_round_trip():
    for board in random_positions():
        for move in board.legal_moves:
            idx = move_to_index(move, board.turn)
            assert 0 <= idx < POLICY_SIZE
            assert index_to_move(idx, board.turn, board) == move, (
                f"{move.uci()} in {board.fen()} did not survive the round trip"
            )


def test_indices_are_unique_per_position():
    for board in random_positions(n_games=25, seed=7):
        _, indices = legal_move_indices(board)
        assert len(set(indices.tolist())) == len(indices), (
            f"two legal moves collided on one index in {board.fen()}"
        )


def test_underpromotions_are_distinct():
    board = chess.Board("8/P6k/8/8/8/8/7K/8 w - - 0 1")
    indices = {
        move_to_index(chess.Move(chess.A7, chess.A8, promotion=piece), chess.WHITE)
        for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    }
    assert len(indices) == 4


def test_plane_shapes_and_packing():
    for board in random_positions(n_games=5, seed=3):
        planes = encode_planes(board)
        assert planes.shape == (N_BINARY_PLANES, 8, 8)
        restored = unpack_planes(pack_planes(planes))
        assert np.array_equal(restored.astype(bool), planes)

        x = encode_position(board)
        assert x.shape == (INPUT_PLANES, 8, 8)
        assert x.dtype == np.float32


def test_canonical_orientation_is_colour_blind():
    """The same position with colours swapped must encode identically."""
    white_to_move = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    black_to_move = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    assert np.array_equal(encode_planes(white_to_move), encode_planes(black_to_move))


def test_mirrored_moves_share_an_index():
    """e2e4 as White and e7e5 as Black are the same move after canonicalising."""
    white = chess.Board()
    black = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
    assert move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE) == move_to_index(
        chess.Move.from_uci("e7e5"), chess.BLACK
    )
    assert white.is_legal(chess.Move.from_uci("e2e4"))
    assert black.is_legal(chess.Move.from_uci("e7e5"))


@pytest.mark.parametrize("fen", [
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",   # castling both sides
    "8/8/8/3pP3/8/8/8/4K2k w - d6 0 2",       # en passant available
])
def test_special_positions_round_trip(fen):
    board = chess.Board(fen)
    for move in board.legal_moves:
        assert index_to_move(move_to_index(move, board.turn), board.turn, board) == move


def test_back_rank_ray_move_is_not_a_promotion():
    """A queen playing a7-b8 must not decode as a promotion (regression)."""
    board = chess.Board("8/q7/8/8/8/8/8/1K5k b - - 0 1")
    move = chess.Move.from_uci("a7b8")
    assert board.is_valid() and board.is_legal(move)
    assert index_to_move(move_to_index(move, board.turn), board.turn, board) == move


def _random_walks(games: int, plies: int):
    rng = random.Random(4)
    starts = [
        chess.Board(),
        chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
        chess.Board("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1"),  # promotions
        chess.Board("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),  # pins and en passant
        chess.Board.from_chess960_pos(100),
    ]
    for game in range(games):
        board = starts[game % len(starts)].copy()
        for _ in range(plies):
            yield board
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))


def test_table_move_generation_matches_python_chess():
    """Same moves in the same order: search breaks ties by position in the list."""
    for board in _random_walks(games=40, plies=80):
        moves, indices = legal_moves_and_indices(board)
        assert moves == list(board.legal_moves), board.fen()
        assert indices == [move_to_index(m, board.turn) for m in moves], board.fen()


def test_batch_encoding_matches_one_at_a_time():
    boards = [b.copy(stack=False) for b in _random_walks(games=15, plies=60)]
    batch = encode_keys([position_key(b) for b in boards])
    assert batch.dtype == np.float32
    np.testing.assert_array_equal(batch, np.stack([encode_position(b) for b in boards]))

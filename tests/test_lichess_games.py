"""Harvesting the bot's own Lichess games into training shards.

The load-bearing rule is which moves become labels. Our side of these
games is the side that lost them, so learning from our own moves would
train the net towards the mistakes being punished. Everything here guards
that boundary; the shard format itself is `ingest`'s and tested there.
"""

from __future__ import annotations

import chess
import chess.pgn
import io
import numpy as np
import pytest

from chessml.data.lichess_games import (
    harvest,
    opponent_rating,
    our_colour,
    positions_from_game,
)
from chessml.encoding import move_to_index

US = "Nazebuilds"


def make_pgn(white=US, black="StrongBot", white_elo=1800, black_elo=2600,
             result="0-1", moves="1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"):
    return (
        f'[White "{white}"]\n[Black "{black}"]\n'
        f'[WhiteElo "{white_elo}"]\n[BlackElo "{black_elo}"]\n'
        f'[Result "{result}"]\n\n{moves} {result}\n\n'
    )


def parse(pgn: str):
    return chess.pgn.read_game(io.StringIO(pgn))


# -- identifying the sides ------------------------------------------------


def test_finds_our_colour_either_way():
    assert our_colour(parse(make_pgn()).headers, US) == chess.WHITE
    assert our_colour(parse(make_pgn(white="StrongBot", black=US)).headers, US) == chess.BLACK


def test_our_colour_is_case_insensitive():
    assert our_colour(parse(make_pgn(white="nazebuilds")).headers, US) == chess.WHITE


def test_a_game_we_did_not_play_has_no_colour():
    assert our_colour(parse(make_pgn(white="A", black="B")).headers, US) is None


def test_opponent_rating_reads_the_other_side():
    headers = parse(make_pgn(white_elo=1800, black_elo=2600)).headers

    assert opponent_rating(headers, chess.WHITE) == 2600
    assert opponent_rating(headers, chess.BLACK) == 1800


def test_a_missing_rating_header_is_zero_not_a_crash():
    game = parse('[White "Nazebuilds"]\n[Black "X"]\n[Result "0-1"]\n\n1. e4 e5 0-1\n\n')

    assert opponent_rating(game.headers, chess.WHITE) == 0


# -- which moves become labels --------------------------------------------


def test_learns_only_from_the_opponents_moves():
    """We were White, so only Black's replies are labels."""
    game = parse(make_pgn())

    rows = positions_from_game(game, US, min_opponent=2000)

    # e5, Nc6, a6 -- three Black moves out of six plies.
    assert len(rows) == 3


def test_the_labelled_move_is_the_one_the_opponent_played():
    game = parse(make_pgn(moves="1. e4 e5"))

    rows = positions_from_game(game, US, min_opponent=2000)

    board = chess.Board()
    board.push_san("e4")
    expected = move_to_index(chess.Move.from_uci("e7e5"), chess.BLACK)
    assert rows[0][2] == expected


def test_include_own_takes_both_sides():
    game = parse(make_pgn())

    rows = positions_from_game(game, US, min_opponent=2000, include_own=True)

    assert len(rows) == 6


def test_skips_opponents_too_weak_to_learn_from():
    game = parse(make_pgn(black_elo=1400))

    assert positions_from_game(game, US, min_opponent=2000) == []


def test_skips_games_that_are_not_ours():
    game = parse(make_pgn(white="A", black="B"))

    assert positions_from_game(game, US, min_opponent=0) == []


def test_skips_a_game_with_no_scoreable_result():
    game = parse(make_pgn(result="*"))

    assert positions_from_game(game, US, min_opponent=2000) == []


# -- value targets --------------------------------------------------------


def test_value_is_from_the_movers_point_of_view():
    """We were White and lost, so Black-to-move positions score +1."""
    game = parse(make_pgn(result="0-1"))

    rows = positions_from_game(game, US, min_opponent=2000)

    assert all(r[3] == 1 for r in rows)


def test_value_flips_with_the_result():
    game = parse(make_pgn(result="1-0"))

    rows = positions_from_game(game, US, min_opponent=2000)

    assert all(r[3] == -1 for r in rows)


def test_a_draw_scores_zero():
    game = parse(make_pgn(result="1/2-1/2"))

    rows = positions_from_game(game, US, min_opponent=2000)

    assert all(r[3] == 0 for r in rows)


# -- writing shards -------------------------------------------------------


def test_harvest_writes_a_shard_the_trainer_can_read(tmp_path):
    pgn = make_pgn() + make_pgn(white="StrongBot", black=US, white_elo=2600, black_elo=1800,
                                result="1-0")

    used, positions = harvest(pgn, US, tmp_path, min_opponent=2000, shard_size=1000)

    assert used == 2
    assert positions == 6
    shards = sorted(tmp_path.glob("shard_*.npz"))
    assert len(shards) == 1
    with np.load(shards[0]) as blob:
        assert set(blob.files) == {"packed", "clock", "move", "value"}
        assert blob["packed"].shape[0] == 6
        assert blob["packed"].dtype == np.uint8
        assert blob["move"].dtype == np.int16
        assert blob["value"].dtype == np.int8


def test_harvest_ignores_unusable_games(tmp_path):
    pgn = make_pgn(black_elo=1200) + make_pgn(white="A", black="B")

    used, positions = harvest(pgn, US, tmp_path, min_opponent=2000)

    assert (used, positions) == (0, 0)


def test_harvest_survives_empty_input(tmp_path):
    assert harvest("", US, tmp_path) == (0, 0)

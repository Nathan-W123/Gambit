"""Turn the bot's own Lichess games into training shards.

The archived dumps in `ingest` are the bulk source, but they are frozen:
whatever the net is bad at today, January 2024 will not have more of it.
The games the bot actually plays are the opposite -- a live stream of
exactly the positions its own move choices lead to, against opponents that
punish exactly its weaknesses.

**Only the opponent's moves are learned from, and that is the whole
point.** Our side of these games is the weak side; copying it would train
the net towards the mistakes that lost the game. The opponents are engines
rated 2300-3000, so their replies are free expert labels on positions this
net actually reaches -- which is data no archive can provide, because no
human ever reached them.

Emitting only opponent-to-move positions keeps the shard format identical
to `ingest`, so `chessml.train` reads the output with no changes:

    python -m chessml.data.lichess_games Nazebuilds data/live --max-games 200
    python -m chessml.train data/live --epochs 1

Note what this changes about the project: the API was previously play-only,
with `database.lichess.org` the sole training source. This makes live games
a second source. It is still supervised imitation, not reinforcement
learning -- the reward is "played by a stronger engine", not "won".
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

import chess
import chess.pgn
import requests

from ..encoding import encode_planes, move_to_index, pack_planes
from .ingest import ShardWriter, _RESULT_SCORE

BASE_URL = "https://lichess.org"

# Below this the opponent is not clearly better than the net, so their
# moves are not obviously worth imitating. Well under the 2400 floor the
# archived shards use, because these positions are on-distribution and
# that is worth more than a couple of hundred rating points of label
# quality.
DEFAULT_MIN_OPPONENT = 2000


def fetch_pgn(
    username: str,
    token: str = "",
    max_games: int = 200,
    perf_type: str = "bullet",
    rated_only: bool = True,
    since: int | None = None,
) -> str:
    """Download a user's games as PGN.

    Unauthenticated works, but a token raises the rate limit, and the bot
    already has one to hand.
    """
    headers = {"Accept": "application/x-chess-pgn"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = {
        "max": max_games,
        "perfType": perf_type,
        "rated": "true" if rated_only else "false",
        "clocks": "false",
        "evals": "false",
        "opening": "false",
    }
    if since is not None:
        params["since"] = since
    r = requests.get(
        f"{BASE_URL}/api/games/user/{username}", headers=headers, params=params, timeout=(10, 120)
    )
    r.raise_for_status()
    return r.text


def opponent_rating(headers, our_colour: chess.Color) -> int:
    """Their Elo, or 0 when the header is missing or unparseable."""
    key = "BlackElo" if our_colour == chess.WHITE else "WhiteElo"
    try:
        return int(headers.get(key, "0"))
    except ValueError:
        return 0


def our_colour(headers, username: str) -> chess.Color | None:
    name = username.lower()
    if headers.get("White", "").lower() == name:
        return chess.WHITE
    if headers.get("Black", "").lower() == name:
        return chess.BLACK
    return None


def positions_from_game(game, username: str, min_opponent: int, include_own: bool = False):
    """Rows for the opponent's moves, in `ingest`'s shard format.

    Returns [] when the game is unusable -- not our game, opponent too
    weak, or a result header we cannot score.
    """
    ours = our_colour(game.headers, username)
    if ours is None:
        return []
    if opponent_rating(game.headers, ours) < min_opponent:
        return []
    score = _RESULT_SCORE.get(game.headers.get("Result", ""))
    if score is None:
        return []

    board = game.board()
    rows = []
    for move in game.mainline_moves():
        learn = include_own or board.turn != ours
        if learn:
            # Value is from the point of view of whoever is about to move,
            # matching `ingest` exactly.
            value = score if board.turn == chess.WHITE else -score
            rows.append(
                (
                    pack_planes(encode_planes(board)),
                    min(board.halfmove_clock, 100),
                    move_to_index(move, board.turn),
                    value,
                )
            )
        board.push(move)
    return rows


def harvest(
    pgn_text: str,
    username: str,
    out_dir: Path,
    min_opponent: int = DEFAULT_MIN_OPPONENT,
    shard_size: int = 100_000,
    include_own: bool = False,
) -> tuple[int, int]:
    """Parse PGN text into shards. Returns (games used, positions written)."""
    stream = io.StringIO(pgn_text)
    writer = ShardWriter(out_dir, shard_size)
    used = 0
    try:
        while True:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            rows = positions_from_game(game, username, min_opponent, include_own)
            if rows:
                writer.add(rows)
                used += 1
    finally:
        writer.close()
    return used, writer.total


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("username", help="the bot account whose games to harvest")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--token", default=os.environ.get("LICHESS_TOKEN", ""))
    p.add_argument("--max-games", type=int, default=200)
    p.add_argument("--perf-type", default="bullet")
    p.add_argument("--min-opponent", type=int, default=DEFAULT_MIN_OPPONENT)
    p.add_argument("--shard-size", type=int, default=100_000)
    p.add_argument("--include-own", action="store_true",
                   help="also learn from our own moves -- trains towards the side "
                        "that lost these games, so off by default")
    a = p.parse_args(argv)

    pgn = fetch_pgn(a.username, a.token, a.max_games, a.perf_type)
    if not pgn.strip():
        print(f"no {a.perf_type} games found for {a.username}", file=sys.stderr)
        return 1

    used, positions = harvest(
        pgn, a.username, a.out_dir, a.min_opponent, a.shard_size, a.include_own
    )
    print(f"{used} games -> {positions} positions in {a.out_dir}")
    if positions == 0:
        print("nothing written -- check --min-opponent and the username", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

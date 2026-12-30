"""Build a polyglot opening book from strong games.

    python tools/build_book.py data/pgn book.bin --min-elo 2400
    python tools/build_book.py https://.../games.pgn.zst book.bin --max-games 200000
    zstdcat games.pgn.zst | python tools/build_book.py - book.bin

A move's weight is two points a win and one a draw for the side playing it,
which is popularity times score: a rare move that happened to win does not
outweigh a main line, and a popular one that loses does not lead.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import chess  # noqa: E402
import chess.pgn  # noqa: E402
import chess.polyglot  # noqa: E402
import zstandard  # noqa: E402

from chessml.data.ingest import (  # noqa: E402
    FilteringGameBuilder,
    game_is_usable,
    open_pgn_stream,
)

MAX_WEIGHT = 0xFFFF
_WHITE_POINTS = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}


def encode_move(board: chess.Board, move: chess.Move) -> int:
    """Polyglot's 16-bit move. Castling is written as king takes own rook."""
    to_square = move.to_square
    if board.is_castling(move):
        rook_file = 7 if board.is_kingside_castling(move) else 0
        to_square = chess.square(rook_file, chess.square_rank(move.from_square))
    promotion = move.promotion - 1 if move.promotion else 0
    return promotion << 12 | move.from_square << 6 | to_square


def sources(source: str):
    """Open text streams for "-", a URL, one file, or a directory of them."""
    if source == "-":
        yield sys.stdin
        return
    paths = [source]
    if Path(source).is_dir():
        paths = sorted(p for p in Path(source).rglob("*") if p.name.endswith((".pgn", ".pgn.zst")))
    for path in paths:
        with open_pgn_stream(path) as stream:
            yield stream


def read_games(streams, min_elo: int):
    """Games from the normal starting position with both players strong."""

    def usable(headers) -> bool:
        return (
            headers.get("Variant", "Standard").lower() == "standard"
            and "FEN" not in headers
            and game_is_usable(headers, min_elo, max_elo=4000, bullet_only=False)
        )

    for stream in streams:
        try:
            while game := chess.pgn.read_game(
                stream, Visitor=lambda: FilteringGameBuilder(predicate=usable)
            ):
                # A skipped game comes back with headers but no movetext.
                if usable(game.headers):
                    yield game
        except zstandard.ZstdError as exc:
            print(f"stream ended early ({exc}) -- keeping what we have", file=sys.stderr)


def collect(games, plies: int, max_games: int | None = None) -> tuple[Counter, Counter, int]:
    """Times played and points scored for every (position key, move)."""
    played, points, total = Counter(), Counter(), 0
    for game in games:
        white = _WHITE_POINTS[game.headers["Result"]]
        board = game.board()
        for move, _ in zip(game.mainline_moves(), range(plies)):
            edge = chess.polyglot.zobrist_hash(board), encode_move(board, move)
            played[edge] += 1
            points[edge] += white if board.turn == chess.WHITE else 2 - white
            board.push(move)
        total += 1
        if total % 10_000 == 0:
            print(f"{total} games, {len(played)} moves", file=sys.stderr)
        if total == max_games:
            break
    return played, points, total


def write_book(out: Path, played: Counter, points: Counter, min_count: int) -> int:
    """Write the moves played often enough. Returns how many there were."""
    by_key = defaultdict(list)
    for (key, move), count in played.items():
        # Weight 0 means "deleted" in the format, so a move that never
        # scored is left out.
        if count >= min_count and points[key, move]:
            by_key[key].append((points[key, move], move))

    entries = 0
    with out.open("wb") as f:
        for key in sorted(by_key):
            moves = sorted(by_key[key], reverse=True)
            scale = min(1.0, MAX_WEIGHT / moves[0][0])
            for weight, move in moves:
                weight = max(1, int(weight * scale))
                f.write(chess.polyglot.ENTRY_STRUCT.pack(key, move, weight, 0))
                entries += 1
    return entries


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("source", help='directory, .pgn, .pgn.zst, https URL, or "-" for stdin')
    p.add_argument("out", type=Path, help="book to write (.bin)")
    p.add_argument("--min-elo", type=int, default=2400, help="both players, at least")
    p.add_argument("--plies", type=int, default=20, help="how deep into each game to read")
    p.add_argument("--min-count", type=int, default=5, help="games a move must appear in")
    p.add_argument("--max-games", type=int, help="stop after this many usable games")
    a = p.parse_args(argv)

    games = read_games(sources(a.source), a.min_elo)
    played, points, total = collect(games, a.plies, a.max_games)
    entries = write_book(a.out, played, points, a.min_count)
    print(f"{a.out}: {entries} moves from {total} games")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

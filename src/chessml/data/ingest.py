"""Turn a Lichess database dump into packed training shards.

The monthly dumps live at https://database.lichess.org/ as `.pgn.zst` files and
are tens of gigabytes, so this streams the archive rather than loading it, and
writes fixed-size `.npz` shards as it goes. Interrupting it is safe: completed
shards stay valid.

Each stored position is 141 bytes:
    packed   136  bit-packed 17x8x8 planes (see chessml.encoding)
    clock      1  halfmove clock, capped at 100
    move       2  policy index of the move actually played
    value      1  game result from the mover's point of view (-1 / 0 / +1)

The source can be a local file or an https URL. Streaming from the URL is
usually what you want: the recent monthly dumps are ~30GB and `--max-positions`
stops the transfer as soon as you have enough, so you download a slice instead
of the archive.

Usage:
    python -m chessml.data.ingest \\
        https://database.lichess.org/standard/lichess_db_standard_rated_2016-01.pgn.zst \\
        data/shards --min-elo 1800 --max-positions 2000000
"""

from __future__ import annotations

import argparse
import functools
import io
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import requests
import zstandard

from ..encoding import encode_planes, move_to_index, pack_planes

BULLET_TIME_CONTROLS = {"30+0", "60+0", "60+1", "120+1"}
_RESULT_SCORE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def open_pgn_stream(source: Path | str):
    """Text stream over a local `.pgn`/`.pgn.zst` or an https URL.

    For a URL the bytes are decompressed as they arrive and never hit disk, so
    stopping early stops the download.
    """
    source = str(source)
    if source.startswith(("http://", "https://")):
        response = requests.get(source, stream=True, timeout=(15, 120))
        response.raise_for_status()
        response.raw.decode_content = False  # the .zst framing is ours to handle
        reader = zstandard.ZstdDecompressor().stream_reader(response.raw)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")

    path = Path(source)
    if path.suffix == ".zst":
        reader = zstandard.ZstdDecompressor().stream_reader(path.open("rb"))
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def game_is_usable(headers, min_elo: int, max_elo: int, bullet_only: bool) -> bool:
    if headers.get("Result") not in _RESULT_SCORE:
        return False
    if headers.get("Termination") == "Abandoned":
        return False
    if bullet_only and headers.get("TimeControl") not in BULLET_TIME_CONTROLS:
        return False
    try:
        white, black = int(headers.get("WhiteElo", 0)), int(headers.get("BlackElo", 0))
    except ValueError:
        return False
    return min_elo <= white <= max_elo and min_elo <= black <= max_elo


class FilteringGameBuilder(chess.pgn.GameBuilder):
    """Parses headers, then skips the movetext of games we do not want.

    Returning SKIP from `end_headers` is python-chess's supported way to avoid
    the cost of parsing moves for a game we are going to discard, which matters
    a lot here: the bullet + rating filters throw away most of the archive.
    """

    def __init__(self, *, predicate, **kwargs):
        super().__init__(**kwargs)
        self._predicate = predicate
        self.skipped = False

    def end_headers(self):
        if not self._predicate(self.game.headers):
            self.skipped = True
            return chess.pgn.SKIP
        return None


def positions_from_game(game, min_plies: int):
    """Yield (packed_planes, clock, move_index, value) for each position."""
    score = _RESULT_SCORE[game.headers["Result"]]
    board = game.board()
    out = []
    for move in game.mainline_moves():
        # Value is always from the point of view of whoever is about to move.
        value = score if board.turn == chess.WHITE else -score
        out.append(
            (
                pack_planes(encode_planes(board)),
                min(board.halfmove_clock, 100),
                move_to_index(move, board.turn),
                value,
            )
        )
        board.push(move)
    return out if len(out) >= min_plies else []


class ShardWriter:
    def __init__(self, out_dir: Path, shard_size: int):
        self.out_dir = out_dir
        self.shard_size = shard_size
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._buf: list[tuple] = []
        self._n_shards = len(list(out_dir.glob("shard_*.npz")))
        self.total = 0

    def add(self, rows) -> None:
        self._buf.extend(rows)
        self.total += len(rows)
        while len(self._buf) >= self.shard_size:
            self._flush(self._buf[: self.shard_size])
            self._buf = self._buf[self.shard_size :]

    def close(self) -> None:
        if self._buf:
            self._flush(self._buf)
            self._buf = []

    def _flush(self, rows) -> None:
        path = self.out_dir / f"shard_{self._n_shards:05d}.npz"
        np.savez_compressed(
            path,
            packed=np.stack([r[0] for r in rows]).astype(np.uint8),
            clock=np.array([r[1] for r in rows], dtype=np.uint8),
            move=np.array([r[2] for r in rows], dtype=np.int16),
            value=np.array([r[3] for r in rows], dtype=np.int8),
        )
        self._n_shards += 1
        print(f"  wrote {path.name} ({len(rows)} positions)", file=sys.stderr)


def ingest(
    source: Path | str,
    out_dir: Path,
    min_elo: int,
    max_elo: int,
    max_positions: int,
    shard_size: int,
    min_plies: int,
    bullet_only: bool,
) -> None:
    predicate = functools.partial(
        game_is_usable, min_elo=min_elo, max_elo=max_elo, bullet_only=bullet_only
    )
    visitor_factory = functools.partial(FilteringGameBuilder, predicate=predicate)

    writer = ShardWriter(out_dir, shard_size)
    stream = open_pgn_stream(source)
    games_seen = games_kept = 0

    try:
        while writer.total < max_positions:
            game = chess.pgn.read_game(stream, Visitor=visitor_factory)
            if game is None:
                break
            games_seen += 1
            # A skipped game comes back with headers but no movetext.
            if not predicate(game.headers):
                continue
            rows = positions_from_game(game, min_plies)
            if rows:
                games_kept += 1
                writer.add(rows)
            if games_seen % 10_000 == 0:
                print(
                    f"{games_seen} games scanned, {games_kept} kept, "
                    f"{writer.total} positions",
                    file=sys.stderr,
                )
    except KeyboardInterrupt:
        print("interrupted -- flushing partial shard", file=sys.stderr)
    except zstandard.ZstdError as exc:
        # Expected when a streamed download is cut short; keep what we parsed.
        print(f"stream ended early ({exc}) -- keeping what we have", file=sys.stderr)
    finally:
        writer.close()
        try:
            stream.close()
        except Exception:
            pass  # tearing down a half-read HTTP stream is noisy and harmless

    print(
        f"done: {games_seen} games scanned, {games_kept} kept, {writer.total} positions",
        file=sys.stderr,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("source", help="local .pgn/.pgn.zst dump, or an https URL to stream")
    p.add_argument("out_dir", type=Path, help="directory to write shards into")
    p.add_argument("--min-elo", type=int, default=1800)
    p.add_argument("--max-elo", type=int, default=4000)
    p.add_argument("--max-positions", type=int, default=20_000_000)
    p.add_argument("--shard-size", type=int, default=250_000)
    p.add_argument("--min-plies", type=int, default=10)
    p.add_argument("--all-time-controls", action="store_true", help="do not filter to bullet")
    a = p.parse_args(argv)

    ingest(
        a.source, a.out_dir, a.min_elo, a.max_elo, a.max_positions,
        a.shard_size, a.min_plies, not a.all_time_controls,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

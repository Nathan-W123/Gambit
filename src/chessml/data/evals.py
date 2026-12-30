"""Turn Lichess's Stockfish evaluations into training shards.

Human games teach the net what people play; these teach it what is good.
Lichess publishes every position its analysis board has evaluated, usually
with several candidate moves scored, which supplies both targets directly:

- **value**: the engine's evaluation as an expected score in [-1, 1],
  instead of one noisy game result;
- **policy**: a distribution over the scored moves, sharp when one move
  stands out and flat when several are equally good.

Shards use the self-play layout (`chessml.data.selfplay`), since the policy
target has the same shape, so `chessml.train` reads them as they are.

    python -m chessml.data.evals \\
        https://database.lichess.org/lichess_db_eval.jsonl.zst \\
        data/evals --max-positions 20000000

The file is ~20 GB; reading stops, and so does the download, once
`--max-positions` is reached. `--skip` starts further in, for fresh data.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import sys
import time
from pathlib import Path

import chess
import numpy as np

from ..encoding import encode_planes, move_to_index, pack_planes
from .ingest import open_pgn_stream

EVAL_POLICY_WIDTH = 8

# Lichess's centipawn -> win probability fit.
_CP_SCALE = 0.00368208
# Softmax temperatures for the policy target. Expected score decides close
# positions; raw centipawns keep "winning" and "winning faster" apart once
# expected score has saturated.
_Q_TEMPERATURE = 0.05
_CP_TEMPERATURE = 150.0


def score_to_cp(pv: dict, sign: int) -> float:
    """Centipawns for the side to move. A mate counts as a large score that
    shrinks with distance, so nearer mates rank higher."""
    if "mate" in pv:
        mate = pv["mate"] * sign
        magnitude = 4000.0 - 50.0 * min(abs(mate), 40)
        return magnitude if mate > 0 else -magnitude
    return float(np.clip(pv["cp"] * sign, -1900, 1900))


def cp_to_value(cp: float) -> float:
    return float(2.0 / (1.0 + np.exp(-_CP_SCALE * cp)) - 1.0)


def position_from_record(record: dict):
    """(packed planes, policy indices, policy probs, value), or None."""
    board = chess.Board(record["fen"] + " 0 1")
    sign = 1 if board.turn == chess.WHITE else -1  # scores are White's view

    deepest = max(record["evals"], key=lambda e: e["depth"])
    value = cp_to_value(score_to_cp(deepest["pvs"][0], sign))

    # Prefer an evaluation that compared several moves for the policy.
    several = [e for e in record["evals"] if len(e["pvs"]) > 1]
    source = max(several, key=lambda e: e["depth"]) if several else deepest

    indices, cps = [], []
    for pv in source["pvs"][:EVAL_POLICY_WIDTH]:
        # Castling arrives as king-takes-rook; parse_uci normalises it.
        move = board.parse_uci(pv["line"].split(" ", 1)[0])
        indices.append(move_to_index(move, board.turn))
        cps.append(score_to_cp(pv, sign))
    if not indices:
        return None

    cps = np.array(cps)
    values = 2.0 / (1.0 + np.exp(-_CP_SCALE * cps)) - 1.0
    logits = values / _Q_TEMPERATURE + cps / _CP_TEMPERATURE
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    idx = np.zeros(EVAL_POLICY_WIDTH, dtype=np.int16)
    prob = np.zeros(EVAL_POLICY_WIDTH, dtype=np.float16)
    idx[: len(indices)] = indices
    prob[: len(indices)] = probs
    return pack_planes(encode_planes(board)), idx, prob, value


def _convert(lines: list[str]) -> dict:
    rows = []
    for line in lines:
        try:
            row = position_from_record(json.loads(line))
        except (ValueError, KeyError, IndexError):
            continue  # malformed record or illegal move: skip it
        if row is not None:
            rows.append(row)
    if not rows:
        return {}
    return {
        "packed": np.stack([r[0] for r in rows]),
        # Evaluations are stored without a halfmove clock.
        "clock": np.zeros(len(rows), dtype=np.int16),
        "policy_idx": np.stack([r[1] for r in rows]),
        "policy_prob": np.stack([r[2] for r in rows]),
        "value": np.array([r[3] for r in rows], dtype=np.float32),
    }


def _chunks(stream, size: int):
    while chunk := list(itertools.islice(stream, size)):
        yield chunk


def ingest(
    source, out_dir: Path, max_positions: int, skip: int = 0, shard_size: int = 250_000, workers: int = 3
) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = len(list(out_dir.glob("eval_*.npz")))
    total, buffered, parts = 0, 0, []
    started = time.perf_counter()

    def flush() -> None:
        nonlocal shard, buffered, parts
        if not parts:
            return
        path = out_dir / f"eval_{shard:05d}.npz"
        # Written under another name first, so a reader never sees half a shard.
        partial = out_dir / f"partial_{shard:05d}.npz"
        np.savez(partial, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
        partial.rename(path)
        shard, buffered, parts = shard + 1, 0, []
        rate = total / (time.perf_counter() - started)
        print(f"  wrote {path.name}: {total:,} positions ({rate:,.0f}/s)", file=sys.stderr, flush=True)

    stream = open_pgn_stream(source)
    wanted = itertools.islice(stream, skip, skip + max_positions)
    with multiprocessing.Pool(workers) as pool:
        # A bounded window: imap alone would read the stream far ahead of
        # the workers and hold it all in memory.
        for window in _chunks(_chunks(wanted, 2000), workers * 8):
            for part in pool.map(_convert, window, chunksize=1):
                if not part:
                    continue
                parts.append(part)
                total += len(part["clock"])
                buffered += len(part["clock"])
                if buffered >= shard_size:
                    flush()
    flush()
    return total


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="local .jsonl/.jsonl.zst, or an https URL to stream")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--max-positions", type=int, default=20_000_000)
    p.add_argument("--skip", type=int, default=0, help="positions to pass over first")
    p.add_argument("--shard-size", type=int, default=250_000)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(argv)
    total = ingest(a.source, a.out_dir, a.max_positions, a.skip, a.shard_size, a.workers)
    print(f"done: {total:,} positions", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

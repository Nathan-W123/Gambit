"""Capture a short real self-play session as a terminal-style transcript.

The output is intended for project updates: it records the same move, score,
search depth, node count, and elapsed time the engine produced while playing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import chess

from chessml.base import load_engine
from chessml.search import SearchEngine


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--plies", type=int, default=28)
    parser.add_argument("--budget-ms", type=float, default=100.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    policy = load_engine(args.checkpoint)
    engine = SearchEngine(policy, default_budget_ms=args.budget_ms)
    board = chess.Board()
    lines = [
        "chess-ml local self-play",
        f"checkpoint: {args.checkpoint.name}",
        f"both sides: alpha-beta search | budget: {args.budget_ms:.0f} ms/move",
        "",
    ]

    for ply in range(args.plies):
        if board.is_game_over(claim_draw=True):
            break
        result = engine.search(board, budget_ms=args.budget_ms)
        san = board.san(result.move)
        side = "W" if board.turn == chess.WHITE else "B"
        move_no = board.fullmove_number
        lines.append(
            f"{move_no:>2}{side}  {san:<7} eval {result.score:+.2f}  "
            f"d{result.depth}  {result.nodes:>3} nodes  {result.elapsed_ms:>5.0f} ms"
        )
        board.push(result.move)

    if board.is_game_over(claim_draw=True):
        lines.append(f"\nstatus: {board.result(claim_draw=True)} ({board.outcome(claim_draw=True).termination.name.lower()})")
    else:
        lines.append(f"\nstatus: live capture after {len(board.move_stack)} plies")
    lines.append(f"fen: {board.fen()}")
    lines.append("pgn: " + chess.Board().variation_san(board.move_stack))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

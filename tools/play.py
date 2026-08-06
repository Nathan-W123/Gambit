"""Play the net in a terminal, no Lichess account required.

    python tools/play.py                      # random weights, for testing the loop
    python tools/play.py checkpoints/latest.pt
    python tools/play.py checkpoints/latest.pt --black --temperature 0.4

Moves are entered in SAN (`Nf3`, `exd5`, `O-O`) or UCI (`g1f3`). `undo` takes
back a full move, `board` reprints, `quit` exits.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running straight from a checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import chess  # noqa: E402

from chessml.engine import PolicyEngine  # noqa: E402
from chessml.model import ChessNet, ModelConfig  # noqa: E402


def render(board: chess.Board, human: chess.Color) -> str:
    """Unicode board, always drawn from the human's side."""
    lines = []
    ranks = range(7, -1, -1) if human == chess.WHITE else range(8)
    files = range(8) if human == chess.WHITE else range(7, -1, -1)
    for rank in ranks:
        row = [f"{rank + 1} "]
        for file in files:
            piece = board.piece_at(chess.square(file, rank))
            row.append(piece.unicode_symbol() if piece else "·")
        lines.append(" ".join(row))
    file_labels = "abcdefgh" if human == chess.WHITE else "hgfedcba"
    lines.append("  " + " ".join(file_labels))
    return "\n".join(lines)


def parse_move(board: chess.Board, text: str) -> chess.Move | None:
    text = text.strip().lstrip("﻿")  # piped input can carry a BOM
    for parser in (board.parse_san, board.parse_uci):
        try:
            return parser(text)
        except ValueError:
            continue
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?", type=Path)
    p.add_argument("--black", action="store_true", help="play as Black")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = always best move")
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)

    if a.checkpoint:
        engine = PolicyEngine.from_checkpoint(a.checkpoint, device=a.device, temperature=a.temperature)
        print(f"loaded {a.checkpoint}")
    else:
        engine = PolicyEngine(ChessNet(ModelConfig()), device=a.device, temperature=a.temperature)
        print("no checkpoint given -- using random weights, it will play nonsense")

    human = chess.BLACK if a.black else chess.WHITE
    board = chess.Board()
    print(render(board, human))

    while not board.is_game_over(claim_draw=True):
        if board.turn == human:
            try:
                text = input("\nyour move> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if text in {"quit", "exit"}:
                return 0
            if text == "board":
                print(render(board, human))
                continue
            if text == "undo":
                for _ in range(2):
                    if board.move_stack:
                        board.pop()
                print(render(board, human))
                continue

            move = parse_move(board, text)
            if move is None or move not in board.legal_moves:
                print("not a legal move -- try SAN (Nf3) or UCI (g1f3)")
                continue
            board.push(move)
        else:
            start = time.perf_counter()
            choice = engine.choose(board)
            elapsed_ms = (time.perf_counter() - start) * 1000
            print(
                f"\nengine: {board.san(choice.move)}  "
                f"(p={choice.confidence:.2f} eval={choice.value:+.2f} "
                f"{elapsed_ms:.0f}ms over {choice.considered} moves)"
            )
            board.push(choice.move)
            print(render(board, human))

    print(f"\ngame over: {board.result()} ({board.outcome().termination.name.lower()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

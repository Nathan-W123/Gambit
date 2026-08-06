"""Sanity-check a trained checkpoint: what does it actually want to play?

Validation top-1 says the net agrees with humans; it does not say the net
plays chess. This looks at its opening preferences, its behaviour in a few
tactical positions, and whether it can finish a game against itself.

    python tools/inspect_net.py checkpoints/bullet2400-6x128/latest.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import chess  # noqa: E402
import numpy as np  # noqa: E402

from chessml.engine import PolicyEngine  # noqa: E402
from chessml.encoding import legal_move_indices  # noqa: E402
from chessml.model import load_checkpoint  # noqa: E402

# Each tactical entry names the move a competent player must find, so the
# output can be read without a board. Every one is asserted legal below --
# an earlier version of this file quietly tested two impossible moves.
POSITIONS = [
    ("starting position", chess.STARTING_FEN, None),
    ("after 1.e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", None),
    ("after 1.e4 e5 2.Nf3", "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2", None),
    ("free queen (Qxd5)", "4k3/8/8/3q4/8/8/3Q4/4K3 w - - 0 1", "d2d5"),
    ("free rook (Bxh8)", "7r/8/8/8/3B4/8/8/4K2k w - - 0 1", "d4h8"),
    ("mate in one (Ra8#)", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8"),
    ("must recapture (exd5)", "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", "e4d5"),
]


def top_moves(engine: PolicyEngine, board: chess.Board, k: int = 5):
    moves, indices = legal_move_indices(board)
    logits, value = engine.evaluate(board)
    masked = logits[indices]
    probs = np.exp(masked - masked.max())
    probs /= probs.sum()
    order = np.argsort(-probs)[:k]
    return [(board.san(moves[i]), float(probs[i])) for i in order], value


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    a = p.parse_args()

    model, blob = load_checkpoint(a.checkpoint)
    print(f"checkpoint: {a.checkpoint}")
    print(f"  epoch {blob.get('epoch')}  step {blob.get('step'):,}  params {model.param_count():,}")
    if blob.get("metrics"):
        m = blob["metrics"]
        print(f"  val top1 {m['top1']:.1%}  policy {m['policy_loss']:.3f}  value {m['value_loss']:.3f}")

    engine = PolicyEngine(model)

    found = total = 0
    for label, fen, want_uci in POSITIONS:
        board = chess.Board(fen)
        moves, value = top_moves(engine, board)
        shown = "  ".join(f"{san} {p:.0%}" for san, p in moves)

        verdict = ""
        if want_uci:
            want = chess.Move.from_uci(want_uci)
            assert board.is_legal(want), f"{label}: {want_uci} is not legal in {fen}"
            total += 1
            want_san = board.san(want)
            hit = moves[0][0] == want_san
            found += hit
            rank = next((i for i, (san, _) in enumerate(moves) if san == want_san), None)
            verdict = (
                f"  -> FOUND {want_san}" if hit
                else f"  -> MISSED {want_san}" + (f" (ranked #{rank + 1})" if rank is not None else " (not in top 5)")
            )
        print(f"\n{label}\n  eval {value:+.2f} | {shown}{verdict}")

    if total:
        print(f"\ntactics: {found}/{total} found as first choice")

    print("\n--- self-play game ---")
    board = chess.Board()
    t0 = time.perf_counter()
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < 200:
        board.push(engine.choose(board, temperature=0.3).move)
    elapsed = time.perf_counter() - t0

    # variation_san validates from the board it is called on, so it must start
    # from the initial position, not the finished one.
    line = chess.Board().variation_san(board.move_stack)
    print(line[:400] + ("..." if len(line) > 400 else ""))
    outcome = board.outcome(claim_draw=True)
    print(f"\nresult: {board.result(claim_draw=True)} "
          f"({outcome.termination.name.lower() if outcome else 'move limit'}) "
          f"in {len(board.move_stack)} plies, {elapsed:.1f}s "
          f"({elapsed / max(len(board.move_stack), 1) * 1000:.0f} ms/move)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

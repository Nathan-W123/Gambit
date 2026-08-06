"""Measure inference latency for a few model sizes on this machine.

Bullet is the constraint that picks the architecture: at 1+1 you get roughly
600ms a move, and the move has to leave room for network round-trip to Lichess.
Run this before committing to a size.

    python tools/bench.py
"""

from __future__ import annotations

import time

import chess
import torch

from chessml.engine import PolicyEngine
from chessml.model import ChessNet, ModelConfig

SIZES = [
    ModelConfig(blocks=4, channels=64),
    ModelConfig(blocks=6, channels=128),
    ModelConfig(blocks=10, channels=128),
    ModelConfig(blocks=10, channels=256),
]

POSITIONS = [
    chess.Board(),
    chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4"),
    chess.Board("r2q1rk1/pp2ppbp/2np1np1/2p5/4P3/2N2N1P/PPPP1PP1/R1BQ1RK1 w - - 0 9"),
    chess.Board("8/5pk1/6p1/8/4R3/5PK1/6P1/8 w - - 0 40"),
]


def bench(config: ModelConfig, reps: int = 40) -> tuple[float, int]:
    torch.manual_seed(0)
    model = ChessNet(config)
    engine = PolicyEngine(model)

    for board in POSITIONS:  # warm up
        engine.choose(board)

    start = time.perf_counter()
    for i in range(reps):
        engine.choose(POSITIONS[i % len(POSITIONS)])
    elapsed_ms = (time.perf_counter() - start) / reps * 1000
    return elapsed_ms, model.param_count()


def main() -> None:
    print(f"torch {torch.__version__}  threads={torch.get_num_threads()}")
    print(f"{'model':>12}  {'params':>12}  {'ms/move':>8}  {'moves/s':>8}")
    for config in SIZES:
        ms, params = bench(config)
        label = f"{config.blocks}x{config.channels}"
        print(f"{label:>12}  {params:>12,}  {ms:>8.1f}  {1000 / ms:>8.0f}")


if __name__ == "__main__":
    main()

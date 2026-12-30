"""Move selection over a network, independent of which backend runs it.

Kept free of torch on purpose. `import torch` costs ~2.5s, and the whole
point of the ONNX backend is not to pay it -- so anything the ONNX path
touches (this module, `search`, the bots) must not import torch, directly
or transitively. `chessml.engine` adds the torch backend on top of this;
`chessml.onnx_engine` adds the ONNX one.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from .encoding import POLICY_SIZE, encode_position, legal_move_indices


@dataclass
class MoveChoice:
    move: chess.Move
    value: float
    confidence: float
    considered: int


class NetEngine:
    """Evaluates positions and returns a legal move, given a forward pass.

    Illegal moves are masked out before the softmax rather than merely
    being down-weighted, so the engine can never emit an illegal move even
    from an undertrained net.
    """

    timed = False  # `choose` answers instantly and takes no budget_ms

    def __init__(self, temperature: float = 0.0):
        self.temperature = temperature

    def _forward(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the network over a (B, 18, 8, 8) float32 batch."""
        raise NotImplementedError

    def evaluate_batch(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward pass over pre-encoded positions, shape (B, 18, 8, 8).

        Search lives or dies on this: one pass over B positions costs far
        less than B separate passes, and the network runs in inference mode
        so batchnorm uses running statistics -- positions in a batch cannot
        influence each other's output.
        """
        if len(inputs) == 0:
            return np.zeros((0, POLICY_SIZE), dtype=np.float32), np.zeros(0, dtype=np.float32)
        return self._forward(np.ascontiguousarray(inputs, dtype=np.float32))

    def evaluate(self, board: chess.Board) -> tuple[np.ndarray, float]:
        """Return (raw policy logits, value) for `board`."""
        logits, values = self.evaluate_batch(encode_position(board)[None])
        return logits[0], float(values[0])

    def evaluate_many(self, boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray]:
        """Batched `evaluate` over whole boards."""
        if not boards:
            return np.zeros((0, POLICY_SIZE), dtype=np.float32), np.zeros(0, dtype=np.float32)
        return self.evaluate_batch(np.stack([encode_position(b) for b in boards]))

    def choose(self, board: chess.Board, temperature: float | None = None) -> MoveChoice:
        moves, indices = legal_move_indices(board)
        if not moves:
            raise ValueError("no legal moves in this position")

        logits, value = self.evaluate(board)
        masked = logits[indices]

        temp = self.temperature if temperature is None else temperature
        if temp <= 0:
            pick = int(masked.argmax())
        else:
            scaled = masked / temp
            probs = np.exp(scaled - scaled.max())
            probs /= probs.sum()
            pick = int(np.random.choice(len(moves), p=probs))

        shifted = masked - masked.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        return MoveChoice(
            move=moves[pick],
            value=value,
            confidence=float(probs[pick]),
            considered=len(moves),
        )


def load_engine(path, device: str = "cpu", **kwargs) -> NetEngine:
    """Build an engine from a checkpoint path, picking the backend by suffix.

    `.onnx` loads the ONNX runtime and never imports torch -- which is the
    point, since that import is most of a cold start. Anything else is a
    torch checkpoint. The import is deliberately inside the branch.
    """
    from pathlib import Path

    path = Path(path)
    if path.suffix == ".onnx":
        from .onnx_engine import OnnxEngine

        return OnnxEngine(path, **kwargs)
    from .engine import PolicyEngine

    return PolicyEngine.from_checkpoint(path, device=device, **kwargs)


def build_player(net: NetEngine, kind: str, settings: dict | None = None):
    """Wrap a net in the requested move selection. `settings` overrides
    `MCTSConfig` fields and only applies to "mcts"."""
    if kind == "mcts":
        from .mcts import MCTSConfig, MCTSEngine

        return MCTSEngine(net, MCTSConfig(**(settings or {})))
    if settings:
        raise ValueError(f"settings only apply to mcts, not {kind}")
    if kind == "alphabeta":
        from .search import SearchEngine

        return SearchEngine(net)
    if kind == "policy":
        return net
    raise ValueError(f"unknown player kind {kind!r}")


def budget_ms(remaining_ms: int, increment_ms: int, ply: int, reserve_ms: int = 300) -> float:
    """How long we are allowed to think, in milliseconds.

    Bullet punishes flagging far more than it punishes a slightly worse
    move, so this is deliberately conservative: spend a fraction of what is
    left, keep the increment, and always hold back a reserve for the network
    call plus network latency.
    """
    usable = max(remaining_ms - reserve_ms, 0)
    expected_moves_left = max(20, 45 - ply // 2)
    budget = usable / expected_moves_left + increment_ms * 0.8
    return float(min(budget, usable))

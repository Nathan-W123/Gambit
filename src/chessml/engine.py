"""Turn the network into something that picks a move under a clock.

There is no search here. A raw policy net is weak-but-instant, which is the
right starting point for bullet; adding a shallow alpha-beta on top is the
obvious next step once the net itself is decent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
import torch

from .encoding import POLICY_SIZE, encode_position, legal_move_indices
from .model import ChessNet, load_checkpoint


@dataclass
class MoveChoice:
    move: chess.Move
    value: float
    confidence: float
    considered: int


class PolicyEngine:
    """Evaluates a position and returns a legal move.

    Illegal moves are masked out before the softmax rather than merely being
    down-weighted, so the engine can never emit an illegal move even from an
    undertrained net.
    """

    def __init__(self, model: ChessNet, device: str = "cpu", temperature: float = 0.0):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.temperature = temperature

    @classmethod
    def from_checkpoint(cls, path: Path | str, device: str = "cpu", **kwargs) -> "PolicyEngine":
        model, _ = load_checkpoint(path, map_location=device)
        return cls(model, device=device, **kwargs)

    @torch.inference_mode()
    def evaluate(self, board: chess.Board) -> tuple[np.ndarray, float]:
        """Return (raw policy logits, value) for `board`.

        Scoped to this call rather than flipping grad mode globally, so holding
        an engine does not quietly break training elsewhere in the process.
        """
        x = torch.from_numpy(encode_position(board)).unsqueeze(0).to(self.device)
        logits, value = self.model(x)
        return logits[0].cpu().numpy(), float(value[0])

    @torch.inference_mode()
    def evaluate_batch(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward pass over pre-encoded positions, shape (B, 18, 8, 8).

        Search lives or dies on this: one pass over B positions costs far
        less than B separate passes, and the network is in eval mode so
        batchnorm uses running statistics -- positions in a batch cannot
        influence each other's output.
        """
        if len(inputs) == 0:
            return np.zeros((0, POLICY_SIZE), dtype=np.float32), np.zeros(0, dtype=np.float32)
        x = torch.from_numpy(np.ascontiguousarray(inputs)).to(self.device)
        logits, values = self.model(x)
        return logits.cpu().numpy(), values.cpu().numpy()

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


def budget_ms(remaining_ms: int, increment_ms: int, ply: int, reserve_ms: int = 300) -> float:
    """How long we are allowed to think, in milliseconds.

    Bullet punishes flagging far more than it punishes a slightly worse move,
    so this is deliberately conservative: spend a fraction of what is left,
    keep the increment, and always hold back a reserve for the network call
    plus network latency.
    """
    usable = max(remaining_ms - reserve_ms, 0)
    expected_moves_left = max(20, 45 - ply // 2)
    budget = usable / expected_moves_left + increment_ms * 0.8
    return float(min(budget, usable))

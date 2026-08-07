"""The torch backend for move selection.

There is no lookahead here -- a raw policy net is weak-but-instant, which
is the right floor for bullet. `chessml.search` wraps this in alpha-beta
when there is clock to spend.

Everything backend-independent lives in `chessml.base`, which stays free
of torch so the ONNX backend can avoid importing it. `MoveChoice` and
`budget_ms` are re-exported here because that is where callers have always
found them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .base import MoveChoice, NetEngine, budget_ms
from .model import ChessNet, load_checkpoint

__all__ = ["MoveChoice", "NetEngine", "PolicyEngine", "budget_ms"]


class PolicyEngine(NetEngine):
    """`NetEngine` backed by the torch model."""

    def __init__(self, model: ChessNet, device: str = "cpu", temperature: float = 0.0):
        super().__init__(temperature=temperature)
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    @classmethod
    def from_checkpoint(cls, path: Path | str, device: str = "cpu", **kwargs) -> "PolicyEngine":
        model, _ = load_checkpoint(path, map_location=device)
        return cls(model, device=device, **kwargs)

    @torch.inference_mode()
    def _forward(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Inference mode is scoped to this call rather than flipping grad
        mode globally, so holding an engine does not quietly break training
        elsewhere in the process."""
        x = torch.from_numpy(inputs).to(self.device)
        logits, values = self.model(x)
        return logits.cpu().numpy(), values.cpu().numpy()

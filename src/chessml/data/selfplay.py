"""Dataset over self-play shards, whose policy target is a distribution.

Supervised shards store one move index per position -- the move a human
played. Self-play shards store the search's *visit distribution* instead,
truncated to the top few moves (see `chessml.selfplay.POLICY_WIDTH`). That
difference is the whole point: a distribution says how close the
alternatives were, and a net trained against it learns the shape of the
search rather than just its conclusion.

Kept sparse rather than expanded to the full 4672-wide policy: a dense
target would be 4672 floats per position, ~10 MB per batch of 512, almost
all of it zeros.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..encoding import unpack_batch

_FIELDS = ("packed", "clock", "policy_idx", "policy_prob", "value")


def selfplay_paths(shard_dir: Path | str) -> list[Path]:
    """Every shard with a soft policy target: self-play or engine-evaluated."""
    paths = [p for kind in ("selfplay", "eval") for p in sorted(Path(shard_dir).glob(f"{kind}_*.npz"))]
    if not paths:
        raise FileNotFoundError(f"no selfplay_*.npz or eval_*.npz files in {shard_dir}")
    return paths


def is_selfplay_dir(shard_dir: Path | str) -> bool:
    return any(any(Path(shard_dir).glob(f"{kind}_*.npz")) for kind in ("selfplay", "eval"))


class SelfPlayDataset(Dataset):
    """Yields (position, policy indices, policy probabilities, value)."""

    def __init__(self, shard_dir: Path | str):
        self.paths = selfplay_paths(shard_dir)
        chunks: dict[str, list[np.ndarray]] = {f: [] for f in _FIELDS}
        for path in self.paths:
            with np.load(path) as blob:
                for field in _FIELDS:
                    chunks[field].append(blob[field])
        for field in ("policy_idx", "policy_prob"):
            # Self-play and evaluation shards keep different numbers of moves.
            width = max(c.shape[1] for c in chunks[field])
            chunks[field] = [
                np.pad(c, ((0, 0), (0, width - c.shape[1]))) if c.shape[1] < width else c
                for c in chunks[field]
            ]
        self._data = {f: np.concatenate(chunks.pop(f)) for f in _FIELDS}
        self._n = self._data["clock"].shape[0]

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int):
        return tuple(t[0] for t in self.batch([i]))

    def batch(self, indices):
        """A whole batch at once; see `chessml.data.dataset.BatchLoader`."""
        rows = np.asarray(indices)
        d = self._data
        prob = d["policy_prob"][rows].astype(np.float32)
        prob /= np.maximum(prob.sum(axis=1, keepdims=True), 1e-9)  # shards may hold float16
        return (
            torch.from_numpy(unpack_batch(d["packed"][rows], d["clock"][rows])),
            torch.from_numpy(d["policy_idx"][rows].astype(np.int64)),
            torch.from_numpy(prob),
            torch.from_numpy(d["value"][rows].astype(np.float32)),
        )


def soft_cross_entropy(logits: torch.Tensor, idx: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a sparse target distribution.

    The dense equivalent -- scattering into a 4672-wide target and calling
    F.cross_entropy -- allocates ten megabytes of mostly zeros per batch.
    Gathering the handful of scored moves gives the same gradient.
    """
    log_probs = torch.log_softmax(logits, dim=1)
    picked = log_probs.gather(1, idx)
    return -(prob * picked).sum(dim=1).mean()


def top1_agreement(logits: torch.Tensor, idx: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """Fraction of positions where the net's best move is the search's."""
    best_target = idx.gather(1, prob.argmax(dim=1, keepdim=True)).squeeze(1)
    return (logits.argmax(dim=1) == best_target).float().mean()

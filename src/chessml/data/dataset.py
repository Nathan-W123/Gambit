"""Torch dataset over the packed shards written by `chessml.data.ingest`.

Shards are loaded into memory once, up front. An earlier version kept only a
couple of decompressed shards cached and pulled the rest on demand, which is
fine for sequential reads and catastrophic for the shuffled reads training
actually does: with 21 shards, nearly every sample evicted the cache and paid
for a fresh decompress, dropping the loader below 34 positions/second. Held in
RAM the same data serves ~47k/s, and 5M positions load in about 1.5s.

That is far more than the net can consume (~120/s on this CPU), so DataLoader
workers are unnecessary here -- and on Windows, where workers are spawned
rather than forked, each one would copy the whole array set.

The cost is memory: positions are kept bit-packed, so budget ~141 bytes each,
about 700 MB for 5M positions. `estimate_memory_mb` reports it before you
commit, and `preload=False` restores the lazy behaviour for datasets that
genuinely cannot fit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..encoding import build_input, unpack_planes

_FIELDS = ("packed", "clock", "move", "value")


def shard_paths(shard_dir: Path | str) -> list[Path]:
    paths = sorted(Path(shard_dir).glob("shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no shard_*.npz files in {shard_dir}")
    return paths


def estimate_memory_mb(shard_dir: Path | str) -> float:
    """Roughly how much RAM `preload=True` will need for this directory."""
    total = 0
    for path in shard_paths(shard_dir):
        with np.load(path) as blob:
            total += blob["clock"].shape[0]
    return total * 141 / 1024**2


class ShardDataset(Dataset):
    def __init__(self, shard_dir: Path | str, preload: bool = True, cache_shards: int = 2):
        self.paths = shard_paths(shard_dir)
        self.preload = preload

        if preload:
            chunks: dict[str, list[np.ndarray]] = {f: [] for f in _FIELDS}
            for path in self.paths:
                with np.load(path) as blob:
                    for field in _FIELDS:
                        chunks[field].append(blob[field])
            self._data = {f: np.concatenate(chunks[f]) for f in _FIELDS}
            self._n = self._data["clock"].shape[0]
        else:
            self.counts = []
            for path in self.paths:
                with np.load(path) as blob:
                    self.counts.append(int(blob["clock"].shape[0]))
            self.offsets = np.cumsum([0] + self.counts)
            self._n = int(self.offsets[-1])
            self.cache_shards = max(1, cache_shards)
            self._cache: dict[int, dict] = {}

    def __len__(self) -> int:
        return self._n

    def _row(self, i: int) -> tuple[np.ndarray, int, int, int]:
        if self.preload:
            d = self._data
            return d["packed"][i], int(d["clock"][i]), int(d["move"][i]), int(d["value"][i])

        shard_idx = int(np.searchsorted(self.offsets, i, side="right") - 1)
        row = i - int(self.offsets[shard_idx])
        if shard_idx not in self._cache:
            if len(self._cache) >= self.cache_shards:
                self._cache.pop(next(iter(self._cache)))
            with np.load(self.paths[shard_idx]) as blob:
                self._cache[shard_idx] = {f: blob[f] for f in _FIELDS}
        s = self._cache[shard_idx]
        return s["packed"][row], int(s["clock"][row]), int(s["move"][row]), int(s["value"][row])

    def __getitem__(self, i: int):
        packed, clock, move, value = self._row(i)
        x = build_input(unpack_planes(packed), clock)
        return (
            torch.from_numpy(x),
            torch.tensor(move, dtype=torch.long),
            torch.tensor(float(value), dtype=torch.float32),
        )


def split_dataset(dataset: Dataset, val_fraction: float = 0.02, seed: int = 0):
    """Deterministic train/val split."""
    n_val = max(1, int(len(dataset) * val_fraction))
    n_train = len(dataset) - n_val
    return torch.utils.data.random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )

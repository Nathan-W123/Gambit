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

from ..encoding import build_input, unpack_batch, unpack_planes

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

    def batch(self, indices):
        """A whole batch at once, which is far faster than row by row."""
        if self.preload:
            rows = np.asarray(indices)
            packed, clock, move, value = (self._data[f][rows] for f in _FIELDS)
        else:
            packed, clock, move, value = (np.array(c) for c in zip(*(self._row(i) for i in indices)))
        return (
            torch.from_numpy(unpack_batch(packed, clock)),
            torch.from_numpy(move.astype(np.int64)),
            torch.from_numpy(value.astype(np.float32)),
        )

    def __getitem__(self, i: int):
        packed, clock, move, value = self._row(i)
        x = build_input(unpack_planes(packed), clock)
        return (
            torch.from_numpy(x),
            torch.tensor(move, dtype=torch.long),
            torch.tensor(float(value), dtype=torch.float32),
        )


class BatchLoader:
    """Iterates a `split_dataset` part in whole batches.

    `DataLoader` builds a batch by collating rows one at a time, which tops
    out below what a GPU, or a CPU with AMX, can train on. Indexing the
    arrays once per batch is many times faster and needs no workers.
    """

    def __init__(self, subset, batch_size: int, shuffle: bool = False, drop_last: bool = False):
        self.source = subset.dataset
        self.indices = np.asarray(subset.indices)
        self.batch_size, self.shuffle, self.drop_last = batch_size, shuffle, drop_last

    def __len__(self) -> int:
        full, rest = divmod(len(self.indices), self.batch_size)
        return full if self.drop_last or not rest else full + 1

    def __iter__(self):
        order = np.random.permutation(self.indices) if self.shuffle else self.indices
        for i in range(len(self)):
            yield self.source.batch(order[i * self.batch_size : (i + 1) * self.batch_size])


def split_dataset(dataset: Dataset, val_fraction: float = 0.02):
    """Deterministic train/val split, holding out the last positions.

    Contiguous rather than random: shards store games move by move, so a
    random split puts neighbouring positions of one game on both sides and
    validation then rewards remembering the game.
    """
    n_val = max(1, int(len(dataset) * val_fraction))
    n_train = len(dataset) - n_val
    return (
        torch.utils.data.Subset(dataset, range(n_train)),
        torch.utils.data.Subset(dataset, range(n_train, len(dataset))),
    )

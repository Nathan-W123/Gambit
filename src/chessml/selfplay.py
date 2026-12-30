"""Self-play: the net generates its own training data by playing itself.

Supervised training copies humans, so it inherits their ceiling and their
mistakes. Self-play has no such ceiling, and the reason it improves rather
than going in circles is worth stating plainly: **MCTS plays better than
the raw net does**. A few hundred simulations produce a move distribution
sharper than the policy head's single forward pass, so training the net
towards its own search output pulls it towards something better than
itself. Repeat, and the search starts from a better prior next time.

Two sources of deliberate randomness keep games from being identical:
Dirichlet noise on the root priors, and sampling moves from the visit
distribution for the opening plies. Without both, the same first position
yields the same game forever and there is nothing new to learn.

    python -m chessml.selfplay checkpoints/latest.onnx data/selfplay --games 50

What lands on disk is `(position, search policy, game result)` per move,
in shards the trainer reads directly -- see `chessml.data.selfplay` for
the format and `--selfplay` in `chessml.train` for the loss it needs.

**On the scale this needs.** Each game here is a few hundred network
evaluations per move, and meaningful reinforcement learning is measured in
millions of games. On one CPU this produces tens of games an hour: enough
to prove the pipeline end to end, not enough to move playing strength. It
is built to be correct and portable so that renting real hardware is the
only thing standing between it and working.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import numpy as np

from .base import load_engine
from .encoding import encode_planes, move_to_index, pack_planes
from .mcts import MCTSConfig, MCTSEngine
from .perf import disable_power_throttling

# Moves kept per position in the policy target. Visits concentrate on a
# handful of moves, so the tail is nearly all zeros; keeping the top slice
# costs almost no signal and keeps shards a fixed, compact shape.
POLICY_WIDTH = 32


@dataclass
class SelfPlayConfig:
    simulations: int = 200
    max_moves: int = 300  # plies, so a stuck game cannot run forever
    temperature_moves: int = 30
    resign_threshold: float | None = -0.95
    resign_confirm: int = 4  # hopeless evaluations in a row, on the side's own moves


@dataclass
class Position:
    packed: np.ndarray
    clock: int
    turn: chess.Color
    policy_idx: np.ndarray
    policy_prob: np.ndarray


@dataclass
class GameRecord:
    positions: list = field(default_factory=list)
    result: str = "*"
    plies: int = 0
    reason: str = ""

    def values(self) -> np.ndarray:
        """Game outcome from each position's mover's point of view."""
        scores = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0, "*": 0.0}
        final = scores.get(self.result, 0.0)
        return np.array(
            [final if p.turn == chess.WHITE else -final for p in self.positions],
            dtype=np.float32,
        )


def _policy_target(result, board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
    """Top-`POLICY_WIDTH` visit distribution as (policy indices, probs)."""
    moves, probs = result.policy(temperature=1.0)
    order = np.argsort(-probs)[:POLICY_WIDTH]
    idx = np.zeros(POLICY_WIDTH, dtype=np.int32)
    prob = np.zeros(POLICY_WIDTH, dtype=np.float32)
    kept = probs[order]
    total = kept.sum()
    for slot, (position, weight) in enumerate(zip(order, kept)):
        idx[slot] = move_to_index(moves[position], board.turn)
        prob[slot] = weight / total if total > 0 else 0.0
    return idx, prob


def play_game(engine: MCTSEngine, config: SelfPlayConfig | None = None, seed: int | None = None) -> GameRecord:
    """One complete self-play game, recorded move by move."""
    config = config or SelfPlayConfig()
    if seed is not None:
        np.random.seed(seed)

    board = chess.Board()
    record = GameRecord()
    # Counted per side: values are from the mover's view, so a lost game
    # reads bad, good, bad, good from one ply to the next.
    hopeless = {chess.WHITE: 0, chess.BLACK: 0}

    while not board.is_game_over(claim_draw=True) and record.plies < config.max_moves:
        result = engine.search(board, simulations=config.simulations, add_noise=True)
        idx, prob = _policy_target(result, board)
        record.positions.append(
            Position(
                packed=pack_planes(encode_planes(board)),
                clock=board.halfmove_clock,
                turn=board.turn,
                policy_idx=idx,
                policy_prob=prob,
            )
        )

        # Sample early, play the best move later: sampling diversifies the
        # openings, and stopping keeps the game's result an honest label
        # for the positions in it.
        temperature = 1.0 if record.plies < config.temperature_moves else 0.0
        moves, probs = result.policy(temperature=temperature)
        pick = int(np.random.choice(len(moves), p=probs)) if temperature else int(np.argmax(probs))
        mover = board.turn
        board.push(moves[pick])
        record.plies += 1

        if config.resign_threshold is not None:
            # Resignation is a throughput decision: playing out a lost
            # position teaches little and costs as much as a real game.
            hopeless[mover] = hopeless[mover] + 1 if result.value < config.resign_threshold else 0
            if hopeless[mover] >= config.resign_confirm:
                record.result = "0-1" if mover == chess.WHITE else "1-0"
                record.reason = "resignation"
                return record

    if board.is_game_over(claim_draw=True):
        record.result = board.result(claim_draw=True)
        record.reason = board.outcome(claim_draw=True).termination.name.lower()
    else:
        record.result = "1/2-1/2"
        record.reason = "move limit"
    return record


def write_shard(path: Path, games: list) -> int:
    """Write games to one shard. Returns the number of positions written."""
    positions = [p for game in games for p in game.positions]
    if not positions:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        packed=np.stack([p.packed for p in positions]),
        clock=np.array([p.clock for p in positions], dtype=np.int16),
        policy_idx=np.stack([p.policy_idx for p in positions]),
        policy_prob=np.stack([p.policy_prob for p in positions]),
        value=np.concatenate([g.values() for g in games]),
    )
    return len(positions)


def generate(
    engine: MCTSEngine,
    out_dir: Path,
    games: int,
    config: SelfPlayConfig | None = None,
    games_per_shard: int = 25,
    verbose: bool = True,
) -> dict:
    config = config or SelfPlayConfig()
    out_dir = Path(out_dir)
    existing = len(list(out_dir.glob("selfplay_*.npz"))) if out_dir.exists() else 0

    tally = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
    batch, shards, total_positions = [], existing, 0
    started = time.perf_counter()

    for number in range(1, games + 1):
        game_started = time.perf_counter()
        record = play_game(engine, config)
        tally[record.result] = tally.get(record.result, 0) + 1
        batch.append(record)
        if verbose:
            print(
                f"game {number}/{games}: {record.result} in {record.plies} plies "
                f"({record.reason}, {len(record.positions)} positions, "
                f"{time.perf_counter() - game_started:.0f}s)",
                flush=True,
            )

        if len(batch) >= games_per_shard or number == games:
            path = out_dir / f"selfplay_{shards:05d}.npz"
            written = write_shard(path, batch)
            total_positions += written
            if verbose and written:
                print(f"  wrote {path.name}: {written:,} positions", flush=True)
            shards += 1
            batch = []

    return {
        "games": games,
        "positions": total_positions,
        "results": tally,
        "seconds": time.perf_counter() - started,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help=".pt or .onnx; .onnx is much faster here")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--simulations", type=int, default=200)
    p.add_argument("--temperature-moves", type=int, default=30)
    p.add_argument("--max-moves", type=int, default=300)
    p.add_argument("--games-per-shard", type=int, default=25)
    p.add_argument("--no-resign", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)

    disable_power_throttling()
    engine = MCTSEngine(
        load_engine(a.checkpoint, device=a.device),
        MCTSConfig(simulations=a.simulations, temperature_moves=a.temperature_moves),
    )
    config = SelfPlayConfig(
        simulations=a.simulations,
        max_moves=a.max_moves,
        temperature_moves=a.temperature_moves,
        resign_threshold=None if a.no_resign else -0.95,
    )
    stats = generate(engine, a.out_dir, a.games, config, games_per_shard=a.games_per_shard)
    print(
        f"\n{stats['games']} games, {stats['positions']:,} positions in "
        f"{stats['seconds'] / 60:.1f} min -- "
        f"W {stats['results'].get('1-0', 0)} / "
        f"D {stats['results'].get('1/2-1/2', 0)} / "
        f"L {stats['results'].get('0-1', 0)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

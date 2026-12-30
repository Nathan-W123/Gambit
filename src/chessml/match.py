"""Head-to-head between two configurations, of one net or of two.

A ladder rating cannot answer "is search helping?". It measures one
configuration at a time, and Glicko needs dozens of games to move -- so
comparing two configurations that way means two accounts, two descents,
and a week. Playing them against each other answers it directly, in
minutes, and every game is a paired comparison on identical weights.

    python -m chessml.match checkpoints/latest.pt --games 20
    python -m chessml.match new.onnx --a mcts --b mcts --b-checkpoint old.onnx
    python -m chessml.match new.onnx --a mcts --b stockfish:2000

The last form plays Stockfish limited to a stated Elo, which puts a number
on absolute strength rather than on a difference between our own versions.

Two pieces of experimental design, both load-bearing:

**Varied openings.** At temperature 0 both sides are deterministic, so
every game from the start position would be the same game. Each pairing
therefore opens with a few plies sampled from the policy at temperature 1.

**Colour-reversed pairs.** The same opening is played twice with the sides
swapped. A lucky opening then helps both sides equally instead of
flattering whichever happened to draw White, which matters enormously at
these sample sizes -- an unpaired 20-game match is mostly noise.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.engine
import numpy as np

from .base import MoveChoice, build_player, load_engine
from .book import with_book
from .perf import disable_power_throttling

# Long enough that a stuck game cannot run forever, generous enough that a
# genuine endgame grind is not scored as a draw it did not earn.
MAX_PLIES = 300


@dataclass
class MatchResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    plies: list[int] = field(default_factory=list)
    reasons: dict[str, int] = field(default_factory=dict)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        """Points per game for side A, in [0, 1]."""
        if not self.games:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games

    @property
    def elo(self) -> float | None:
        """Elo difference implied by the score, or None if it is a shutout.

        A 0% or 100% score implies an infinite difference, which is an
        artefact of the sample rather than a measurement -- report it as
        unbounded instead of printing a made-up number.
        """
        s = self.score
        if s <= 0.0 or s >= 1.0:
            return None
        return -400.0 * math.log10(1.0 / s - 1.0)

    @property
    def margin(self) -> float:
        """Rough 95% interval on the score, in Elo.

        Standard error of a per-game score treated as a proportion. Crude
        -- it ignores the pairing that reduces variance -- so it errs
        towards claiming less than the design actually delivers.
        """
        n = self.games
        if n < 2:
            return float("inf")
        s = self.score
        se = math.sqrt(max(s * (1 - s), 0.01) / n)
        lo, hi = max(s - 1.96 * se, 1e-6), min(s + 1.96 * se, 1 - 1e-6)
        return (-400.0 * math.log10(1 / hi - 1) - -400.0 * math.log10(1 / lo - 1)) / 2


class UciPlayer:
    """An external UCI engine, limited to an Elo, as an opponent."""

    timed = True

    def __init__(self, path: str, elo: int):
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo, "Threads": 1})

    def choose(self, board: chess.Board, budget_ms: float = 100.0) -> MoveChoice:
        limit = chess.engine.Limit(time=budget_ms / 1000.0)
        move = self.engine.play(board, limit).move
        return MoveChoice(move=move, value=0.0, confidence=1.0, considered=board.legal_moves.count())

    def close(self) -> None:
        self.engine.quit()


def sample_opening(engine, plies: int, rng: random.Random) -> chess.Board:
    """A short opening drawn from the policy, not from uniform noise.

    Random legal moves would produce positions no trained net has an
    opinion about, which measures the wrong thing. Sampling from the
    policy at temperature 1 keeps the openings plausible while still
    differing game to game.
    """
    board = chess.Board()
    original = getattr(engine, "temperature", 0.0)
    engine.temperature = 1.0
    try:
        for _ in range(plies):
            if board.is_game_over():
                break
            legal = list(board.legal_moves)
            # The engine's own sampling is seeded globally; nudge it with
            # the rng so a fixed --seed reproduces the whole match.
            if rng.random() < 0.5:
                board.push(engine.choose(board).move)
            else:
                board.push(rng.choice(legal))
    finally:
        engine.temperature = original
    return board


def play_game(white, black, opening: chess.Board, budget_ms: float) -> tuple[float, str, int]:
    """Play one game out. Returns (white's score, reason, plies played)."""
    board = opening.copy()
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < MAX_PLIES:
        engine = white if board.turn == chess.WHITE else black
        if getattr(engine, "timed", False):
            choice = engine.choose(board, budget_ms=budget_ms)
        else:
            choice = engine.choose(board)
        if choice.move not in board.legal_moves:  # cannot happen; loud if it does
            raise RuntimeError(f"illegal move {choice.move} in {board.fen()}")
        board.push(choice.move)

    plies = len(board.move_stack) - len(opening.move_stack)
    if len(board.move_stack) >= MAX_PLIES and not board.is_game_over(claim_draw=True):
        return 0.5, "too_long", plies
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5, outcome.termination.name.lower() if outcome else "unknown", plies
    return (1.0 if outcome.winner == chess.WHITE else 0.0), outcome.termination.name.lower(), plies


def run_match(
    engine_a,
    engine_b,
    games: int,
    budget_ms: float,
    opening_plies: int,
    opening_engine,
    seed: int = 0,
    on_game=None,
) -> MatchResult:
    """Play `games` games, in colour-reversed pairs, A's score reported."""
    rng = random.Random(seed)
    result = MatchResult()
    pairs = (games + 1) // 2
    for pair in range(pairs):
        opening = sample_opening(opening_engine, opening_plies, rng)
        for a_is_white in (True, False):
            if result.games >= games:
                break
            white, black = (engine_a, engine_b) if a_is_white else (engine_b, engine_a)
            white_score, reason, plies = play_game(white, black, opening, budget_ms)
            a_score = white_score if a_is_white else 1.0 - white_score

            if a_score == 1.0:
                result.wins += 1
            elif a_score == 0.5:
                result.draws += 1
            else:
                result.losses += 1
            result.plies.append(plies)
            result.reasons[reason] = result.reasons.get(reason, 0) + 1
            if on_game:
                on_game(result, a_is_white, a_score, reason, plies)
    return result


def parse_settings(text: str) -> dict:
    """"c_puct=2.0,batch_size=16" as a dict, integers kept as integers."""
    settings = {}
    for item in filter(None, text.split(",")):
        name, _, value = item.partition("=")
        settings[name.strip()] = int(value) if value.strip().lstrip("-").isdigit() else float(value)
    return settings


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--a", default="alphabeta", choices=["mcts", "alphabeta", "policy"])
    p.add_argument("--b", default="policy", help="mcts | alphabeta | policy | stockfish:ELO")
    p.add_argument("--b-checkpoint", type=Path, help="net for side B (default: the same one)")
    p.add_argument("--a-set", type=parse_settings, default={}, metavar="NAME=VALUE,...",
                   help="MCTSConfig overrides for side A, e.g. c_puct=2.0,batch_size=16")
    p.add_argument("--b-set", type=parse_settings, default={}, metavar="NAME=VALUE,...")
    p.add_argument("--a-book", type=Path, metavar="PATH",
                   help="polyglot opening book for side A only (sampled openings soon leave "
                        "it, so lower --opening-plies to measure one)")
    p.add_argument("--a-book-best", action="store_true",
                   help="side A always plays the top book move, not a weighted random one")
    p.add_argument("--a-syzygy", type=Path, metavar="DIR",
                   help="syzygy endgame tablebases for side A only")
    p.add_argument("--stockfish", default=shutil.which("stockfish") or "/usr/games/stockfish")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--budget-ms", type=float, default=600.0,
                   help="thinking time a move for searching sides (1+1 affords ~600ms)")
    p.add_argument("--opening-plies", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=None,
                   help="inference threads (.onnx only); 1 lets several matches share a machine")
    a = p.parse_args(argv)

    disable_power_throttling()
    np.random.seed(a.seed)  # the policy samples openings from numpy's global state

    def net(path: Path):
        extra = {"threads": a.threads} if path.suffix == ".onnx" else {}
        return load_engine(path, device=a.device, temperature=0.0, **extra)

    side_a = build_player(net(a.checkpoint), a.a, a.a_set)
    side_a = with_book(side_a, a.a_book, a.a_syzygy, a.a_book_best, random.Random(a.seed))
    if a.b.startswith("stockfish:"):
        side_b = UciPlayer(a.stockfish, int(a.b.split(":")[1]))
    else:
        side_b = build_player(net(a.b_checkpoint or a.checkpoint), a.b, a.b_set)

    print(f"{a.a} vs {a.b}, {a.games} games, {a.budget_ms:.0f}ms/move, "
          f"{a.opening_plies}-ply sampled openings")

    started = time.perf_counter()

    def report(res, a_white, score, reason, plies):
        tag = {1.0: "A wins", 0.5: "draw", 0.0: "B wins"}[score]
        print(f"  game {res.games:>3}  A as {'W' if a_white else 'B'}  "
              f"{tag:<7} {reason:<20} {plies:>3} plies   "
              f"running: +{res.wins} ={res.draws} -{res.losses}", flush=True)

    try:
        result = run_match(
            side_a, side_b,
            games=a.games,
            budget_ms=a.budget_ms,
            opening_plies=a.opening_plies,
            opening_engine=net(a.checkpoint),
            seed=a.seed,
            on_game=report,
        )
    finally:
        if isinstance(side_b, UciPlayer):
            side_b.close()

    elapsed = time.perf_counter() - started
    print(f"\nA ({a.a}) scored {result.score:.1%} "
          f"(+{result.wins} ={result.draws} -{result.losses}) over {result.games} games")
    if result.elo is None:
        print("  elo: unbounded (shutout -- one side never scored)")
    else:
        print(f"  elo: {result.elo:+.0f} +/- {result.margin:.0f}")
    print(f"  mean game length: {sum(result.plies) / max(len(result.plies), 1):.0f} plies")
    print(f"  endings: {dict(sorted(result.reasons.items(), key=lambda kv: -kv[1]))}")
    print(f"  {elapsed:.0f}s total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

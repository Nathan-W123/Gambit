"""Policy-guided alpha-beta search on top of the network.

`engine.PolicyEngine` plays on instinct: one forward pass, take the highest
legal logit, no lookahead. That is fast and blind -- it hangs pieces to any
two-move tactic. This module wraps the same network in a search that
actually looks ahead, and is a drop-in for `PolicyEngine.choose`.

The design is shaped by one hard number: this net evaluates in ~9ms on this
CPU, and a 1+1 bullet game gives ~600ms a move. That is a budget of roughly
70 sequential evaluations per move -- four orders of magnitude less than a
conventional engine gets. Two consequences drive everything here:

**Width is bought, not free.** A full-width search would spend its whole
budget failing to finish depth 2. Instead the policy head orders moves and
only the top few per ply are searched at all (`widths`), so the tree is
deep and narrow rather than shallow and wide. This is the trade a strong
policy makes possible: the moves it ranks first are usually the moves worth
searching, so pruning on prior costs far less than it would with a
hand-written move ordering.

**Batching multiplies the budget.** At the frontier every child of a node
is evaluated in a single forward pass, which on CPU costs a fraction of
evaluating them one at a time. That is why `depth == 1` has its own code
path rather than falling out of the recursion.

Deliberately absent: quiescence search. It is the standard cure for the
horizon effect, and with a ~70-evaluation budget its cost cannot be
justified -- the value head already scores positions rather than counting
material, which softens (does not remove) the same problem. Revisit once
inference moves to the iGPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import chess
import chess.polyglot
import numpy as np

from .base import MoveChoice, NetEngine
from .encoding import encode_position, legal_move_indices

# Comfortably outside the value head's [-1, 1] range, so any mate score
# beats any evaluation. Mate scores carry their distance from the root so
# that a faster mate outranks a slower one.
MATE_SCORE = 1000.0
MATE_THRESHOLD = MATE_SCORE - 100.0

# Moves searched per ply, indexed by depth from the root (the last entry
# repeats). Wide at the root where mistakes are unrecoverable, narrow
# deeper where the policy's ranking is doing most of the work.
DEFAULT_WIDTHS = (10, 6, 4, 3, 2)

EXACT, LOWER, UPPER = 0, 1, 2


class _TimeUp(Exception):
    """Raised to unwind a search whose budget expired mid-tree."""


@dataclass
class SearchResult:
    move: chess.Move
    score: float
    depth: int
    nodes: int
    evaluations: int
    elapsed_ms: float
    pv: list[chess.Move] = field(default_factory=list)

    @property
    def is_mate(self) -> bool:
        return abs(self.score) >= MATE_THRESHOLD

    @property
    def mate_in(self) -> int | None:
        """Moves (not plies) to mate, negative if we are the one being mated."""
        if not self.is_mate:
            return None
        plies = int(MATE_SCORE - abs(self.score))
        moves = (plies + 1) // 2
        return moves if self.score > 0 else -moves


@dataclass
class _Entry:
    depth: int
    score: float
    flag: int
    move: chess.Move | None


class SearchEngine:
    """Alpha-beta over the policy/value net, bounded by a time budget.

    Interface-compatible with `PolicyEngine.choose`, so both bots can use
    either without knowing which they hold.
    """

    timed = True  # `choose` accepts budget_ms

    def __init__(
        self,
        policy: NetEngine,
        widths: Sequence[int] = DEFAULT_WIDTHS,
        max_depth: int = 6,
        default_budget_ms: float = 400.0,
        cache_size: int = 100_000,
        warmup: bool = True,
    ):
        if not widths or min(widths) < 1:
            raise ValueError("widths must be non-empty and positive")
        self.policy = policy
        self.widths = tuple(widths)
        self.max_depth = max_depth
        self.default_budget_ms = default_budget_ms
        self.cache_size = cache_size
        self._values: dict[int, float] = {}
        self._priors: dict[int, np.ndarray] = {}
        self._tt: dict[int, _Entry] = {}
        self.nodes = 0
        self.evaluations = 0
        if warmup:
            self.warmup()

    def warmup(self) -> None:
        """Force torch's one-off lazy initialisation now rather than on the
        first move of a game, which would overrun a bullet budget exactly
        when the clock is least forgiving.

        Both batch shapes have to be warmed: measured here, a cold
        single-position forward pass costs ~365ms against ~8ms warm, and
        warming a batch does *not* warm it -- torch takes a different path
        for batch size 1, which is the path every interior node uses.
        """
        probe = encode_position(chess.Board())
        self.policy.evaluate_batch(np.stack([probe]))
        self.policy.evaluate_batch(np.stack([probe] * self.widths[0]))
        self._values.clear()
        self._priors.clear()

    # -- evaluation ------------------------------------------------------

    def _width(self, ply: int) -> int:
        return self.widths[min(ply, len(self.widths) - 1)]

    def _evict(self, cache: dict) -> None:
        if len(cache) > self.cache_size:
            cache.clear()  # a plain flush beats tracking recency at this size

    def _evict_evaluations(self) -> None:
        """Flush the priors and values caches together.

        They are keyed by the same hash and `_priors_and_value` reads one
        expecting the other to agree. `_value_of` writes only `_values`,
        so it overflows first -- and clearing it alone used to leave
        `_priors` entries whose partner was gone, which surfaced live as
        `KeyError(<zobrist hash>)` killing a game thread mid-game.
        """
        if len(self._values) > self.cache_size or len(self._priors) > self.cache_size:
            self._values.clear()
            self._priors.clear()

    def _priors_and_value(self, board: chess.Board, moves: list[chess.Move]) -> tuple[np.ndarray, float]:
        """Softmax priors over `moves` (in order) plus the position's value."""
        key = chess.polyglot.zobrist_hash(board)
        cached = self._priors.get(key)
        cached_value = self._values.get(key)
        # Both must be present: a half-populated pair means recomputing,
        # never raising. Losing a cache hit costs one forward pass; raising
        # here kills the game thread and forfeits on time.
        if cached is not None and cached_value is not None and len(cached) == len(moves):
            return cached, cached_value

        logits, value = self.policy.evaluate(board)
        self.evaluations += 1
        _, indices = legal_move_indices(board)
        masked = logits[indices]
        shifted = masked - masked.max()
        priors = np.exp(shifted)
        priors /= priors.sum()

        self._evict_evaluations()
        self._priors[key] = priors
        self._values[key] = float(value)
        return priors, float(value)

    def _value_of(self, board: chess.Board) -> float:
        key = chess.polyglot.zobrist_hash(board)
        cached = self._values.get(key)
        if cached is not None:
            return cached
        _, value = self.policy.evaluate(board)
        self.evaluations += 1
        self._evict_evaluations()
        self._values[key] = float(value)
        return float(value)

    # -- terminal states -------------------------------------------------

    @staticmethod
    def _terminal_score(board: chess.Board, ply: int) -> float | None:
        """Score from the side-to-move's point of view, or None if the game
        is still on. Draws by repetition/50-move are scored as draws even
        at two-fold, the usual search convention: a line that repeats once
        can repeat again, and treating it as drawn stops the search
        chasing it."""
        if board.is_checkmate():
            return -MATE_SCORE + ply
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.halfmove_clock >= 100
            or board.is_repetition(2)
        ):
            return 0.0
        return None

    # -- search ----------------------------------------------------------

    def _ordered_moves(self, board: chess.Board, ply: int, tt_move: chess.Move | None) -> tuple[list[chess.Move], float]:
        moves = list(board.legal_moves)
        if not moves:
            return [], 0.0
        priors, value = self._priors_and_value(board, moves)
        order = np.argsort(-priors)[: self._width(ply)]
        chosen = [moves[i] for i in order]
        if tt_move is not None and tt_move in moves:
            # The best move from a previous (shallower) iteration is the
            # single most valuable ordering hint there is -- search it
            # first even if this iteration's priors would have pruned it.
            if tt_move in chosen:
                chosen.remove(tt_move)
            chosen.insert(0, tt_move)
        return chosen, value

    def _frontier_scores(self, board: chess.Board, moves: list[chess.Move], ply: int) -> list[float]:
        """Scores for `moves` when their children are leaves, in one batch.

        Terminal children are scored exactly and excluded from the batch;
        everything else is encoded, evaluated together, and negated (the
        net's value is from the child's mover's point of view, and the
        child moves for the opponent).
        """
        scores: list[float | None] = [None] * len(moves)
        pending: list[int] = []
        encoded: list[np.ndarray] = []
        keys: list[int] = []

        for i, move in enumerate(moves):
            board.push(move)
            try:
                terminal = self._terminal_score(board, ply + 1)
                if terminal is not None:
                    scores[i] = -terminal
                    continue
                key = chess.polyglot.zobrist_hash(board)
                cached = self._values.get(key)
                if cached is not None:
                    scores[i] = -cached
                    continue
                pending.append(i)
                keys.append(key)
                encoded.append(encode_position(board))
            finally:
                board.pop()

        if pending:
            _, values = self.policy.evaluate_batch(np.stack(encoded))
            self.evaluations += len(pending)
            self._evict_evaluations()
            for i, key, value in zip(pending, keys, values):
                self._values[key] = float(value)
                scores[i] = -float(value)

        return [s for s in scores]  # every slot is filled by construction

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
        deadline: float | None,
    ) -> tuple[float, list[chess.Move]]:
        if deadline is not None and time.perf_counter() > deadline:
            raise _TimeUp
        self.nodes += 1

        terminal = self._terminal_score(board, ply)
        if terminal is not None:
            return terminal, []

        key = chess.polyglot.zobrist_hash(board)
        entry = self._tt.get(key)
        tt_move = entry.move if entry else None
        if entry is not None and entry.depth >= depth:
            if entry.flag == EXACT:
                return entry.score, [entry.move] if entry.move else []
            if entry.flag == LOWER and entry.score > alpha:
                alpha = entry.score
            elif entry.flag == UPPER and entry.score < beta:
                beta = entry.score
            if alpha >= beta:
                return entry.score, [entry.move] if entry.move else []

        if depth <= 0:
            return self._value_of(board), []

        moves, _ = self._ordered_moves(board, ply, tt_move)
        if not moves:  # no legal moves is terminal, and was handled above
            return self._terminal_score(board, ply) or 0.0, []

        original_alpha = alpha
        best_score = -np.inf
        best_move: chess.Move | None = None
        best_line: list[chess.Move] = []

        if depth == 1:
            # Frontier: children are leaves, so evaluate them all at once
            # instead of one forward pass at a time. No cutoffs are lost --
            # nothing deeper would have been searched anyway.
            for move, score in zip(moves, self._frontier_scores(board, moves, ply)):
                if score > best_score:
                    best_score, best_move, best_line = score, move, [move]
                if best_score >= beta:
                    break
        else:
            for move in moves:
                board.push(move)
                try:
                    score, line = self._negamax(board, depth - 1, -beta, -max(alpha, best_score), ply + 1, deadline)
                    score = -score
                finally:
                    board.pop()
                if score > best_score:
                    best_score, best_move, best_line = score, move, [move] + line
                if best_score >= beta:
                    break

        flag = EXACT
        if best_score <= original_alpha:
            flag = UPPER
        elif best_score >= beta:
            flag = LOWER
        self._evict(self._tt)
        self._tt[key] = _Entry(depth=depth, score=best_score, flag=flag, move=best_move)
        return best_score, best_line

    def search(self, board: chess.Board, budget_ms: float | None = None) -> SearchResult:
        """Iteratively deepen until the budget runs out; return the best move.

        Depth 1 always completes regardless of the budget, so there is
        always a searched move to play. Deeper iterations are abandoned
        wholesale if time runs out -- a half-finished iteration has
        examined only its first few moves and its "best" is not comparable
        with the previous depth's.
        """
        if not list(board.legal_moves):
            raise ValueError("no legal moves in this position")

        started = time.perf_counter()
        budget = self.default_budget_ms if budget_ms is None else budget_ms
        deadline = started + max(budget, 0.0) / 1000.0
        self.nodes = 0
        self.evaluations = 0

        working = board.copy()
        best = SearchResult(
            move=list(board.legal_moves)[0], score=0.0, depth=0, nodes=0, evaluations=0, elapsed_ms=0.0
        )

        for depth in range(1, self.max_depth + 1):
            try:
                score, line = self._negamax(
                    working, depth, -np.inf, np.inf, 0, None if depth == 1 else deadline
                )
            except _TimeUp:
                break
            if line:
                best = SearchResult(
                    move=line[0],
                    score=float(score),
                    depth=depth,
                    nodes=self.nodes,
                    evaluations=self.evaluations,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    pv=line,
                )
            if abs(score) >= MATE_THRESHOLD:
                break  # a forced mate will not improve with more depth
            if time.perf_counter() > deadline:
                break

        best.nodes = self.nodes
        best.evaluations = self.evaluations
        best.elapsed_ms = (time.perf_counter() - started) * 1000.0
        return best

    def choose(
        self,
        board: chess.Board,
        temperature: float | None = None,
        budget_ms: float | None = None,
    ) -> MoveChoice:
        """Drop-in for `PolicyEngine.choose`.

        `temperature` is accepted for interface compatibility and ignored:
        search is deterministic, and sampling among searched moves would
        mean knowingly playing a move the search rated worse.
        """
        result = self.search(board, budget_ms=budget_ms)
        moves = list(board.legal_moves)
        priors, _ = self._priors_and_value(board, moves)
        confidence = float(priors[moves.index(result.move)]) if result.move in moves else 0.0
        return MoveChoice(
            move=result.move,
            value=float(np.clip(result.score, -1.0, 1.0)),
            confidence=confidence,
            considered=len(moves),
        )

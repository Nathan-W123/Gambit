"""Monte Carlo tree search, PUCT flavour -- the AlphaZero shape.

Two reasons this exists alongside `chessml.search`:

**It plays better with this kind of net.** Alpha-beta wants a fast, sharp
evaluation and gets its strength from depth. A policy/value net gives the
opposite: a slow but well-informed evaluation, and a prior that says which
moves are worth looking at. MCTS spends its budget where the prior and the
returned values agree there is something to find, rather than sweeping a
fixed width at every ply.

**It is what self-play learns from.** A search that returns only a best
move teaches almost nothing -- one move index per position. MCTS returns
*visit counts*, a full distribution over moves that encodes how close the
alternatives were. Training against that distribution is the difference
between copying a decision and copying the reasoning behind it, and it is
why `chessml.selfplay` drives games with this rather than with alpha-beta.

The search is deliberately sequential: one position evaluated per
simulation, no virtual loss, no leaf batching. With ONNX inference at
~1ms a position, 200 simulations is ~200ms, which fits the budgets here;
batched MCTS is a real speedup but it changes the search's behaviour
(virtual loss biases selection) and that trade is not worth taking
blind.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import chess
import numpy as np

from .base import MoveChoice, NetEngine
from .encoding import legal_move_indices


@dataclass
class MCTSConfig:
    simulations: int = 200
    # Exploration weight. Higher trusts the prior less and spreads visits
    # wider; 1.5 is the usual starting point for chess.
    c_puct: float = 1.5
    # Root noise, used in self-play only: without it every game from the
    # same position is identical and the net learns nothing new.
    dirichlet_alpha: float = 0.3
    dirichlet_weight: float = 0.25
    # Plies to sample moves for before switching to the most-visited move.
    # Sampling early diversifies openings; playing greedily later keeps the
    # game's result an honest signal about the position.
    temperature_moves: int = 30
    temperature: float = 1.0


@dataclass
class Node:
    prior: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    children: dict | None = field(default=None)  # move -> Node
    terminal: float | None = None  # value from this node's mover's view

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0

    @property
    def expanded(self) -> bool:
        return self.children is not None


@dataclass
class MCTSResult:
    move: chess.Move
    visits: dict  # move -> visit count
    value: float  # root value estimate, from the mover's point of view
    simulations: int
    elapsed_ms: float

    def policy(self, temperature: float = 1.0) -> tuple[list, np.ndarray]:
        """Moves and their search probabilities -- the training target.

        Temperature 0 collapses onto the most-visited move; 1 returns the
        visit distribution as-is.
        """
        moves = list(self.visits)
        counts = np.array([self.visits[m] for m in moves], dtype=np.float64)
        if counts.sum() == 0:
            return moves, np.full(len(moves), 1.0 / max(len(moves), 1))
        if temperature <= 0:
            probs = np.zeros_like(counts)
            probs[int(counts.argmax())] = 1.0
            return moves, probs
        scaled = counts ** (1.0 / temperature)
        return moves, scaled / scaled.sum()


def terminal_value(board: chess.Board) -> float | None:
    """Game-over value from the side to move's point of view, else None."""
    if board.is_checkmate():
        return -1.0
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.halfmove_clock >= 100
        or board.is_repetition(3)
    ):
        return 0.0
    return None


class MCTSEngine:
    """PUCT search over the policy/value net. Drop-in for `NetEngine.choose`."""

    def __init__(self, policy: NetEngine, config: MCTSConfig | None = None):
        self.policy = policy
        self.config = config or MCTSConfig()

    # -- expansion and selection ----------------------------------------

    def _expand(self, node: Node, board: chess.Board, noise: bool = False) -> float:
        moves, indices = legal_move_indices(board)
        if not moves:
            node.children = {}
            node.terminal = terminal_value(board) or 0.0
            return node.terminal

        logits, value = self.policy.evaluate(board)
        masked = logits[indices]
        shifted = masked - masked.max()
        priors = np.exp(shifted)
        priors /= priors.sum()

        if noise and len(moves) > 1:
            alpha = np.full(len(moves), self.config.dirichlet_alpha)
            sample = np.random.dirichlet(alpha)
            weight = self.config.dirichlet_weight
            priors = (1 - weight) * priors + weight * sample

        node.children = {m: Node(prior=float(p)) for m, p in zip(moves, priors)}
        return float(value)

    def _select(self, node: Node) -> tuple[chess.Move, Node]:
        sqrt_visits = math.sqrt(max(node.visits, 1))
        best_score, best = -math.inf, None
        for move, child in node.children.items():
            # Unvisited children are scored at 0 rather than at the
            # parent's Q: in a position that already looks lost, inheriting
            # Q would make every untried move look equally lost and the
            # search would stop exploring exactly where it needs to.
            exploit = child.q if child.visits else 0.0
            explore = self.config.c_puct * child.prior * sqrt_visits / (1 + child.visits)
            score = exploit + explore
            if score > best_score:
                best_score, best = score, (move, child)
        return best

    def _simulate(self, node: Node, board: chess.Board) -> float:
        """One simulation. Returns the value from `node`'s mover's view."""
        if node.terminal is not None:
            return node.terminal
        if not node.expanded:
            terminal = terminal_value(board)
            if terminal is not None:
                node.terminal = terminal
                node.children = {}
                return terminal
            return self._expand(node, board)

        if not node.children:  # expanded but no legal moves
            return node.terminal or 0.0

        move, child = self._select(node)
        board.push(move)
        try:
            # Negated crossing the ply: a child's value is from the
            # opponent's point of view, and every edge stores values from
            # the point of view of the player choosing at that edge.
            value = -self._simulate(child, board)
        finally:
            board.pop()

        # Incremented here and only here: a node's visit count is bumped by
        # its parent after the recursion returns. Doing it at both levels
        # double-counts every node on the path, which inflates the
        # exploration term and flattens the visit distribution -- the very
        # thing self-play is meant to learn from.
        child.visits += 1
        child.value_sum += value
        return value

    # -- public API ------------------------------------------------------

    def search(
        self,
        board: chess.Board,
        simulations: int | None = None,
        add_noise: bool = False,
        budget_ms: float | None = None,
    ) -> MCTSResult:
        if not any(board.legal_moves):
            raise ValueError("no legal moves in this position")

        started = time.perf_counter()
        total = simulations if simulations is not None else self.config.simulations
        deadline = started + budget_ms / 1000.0 if budget_ms else None

        root = Node()
        root_value = self._expand(root, board, noise=add_noise)
        root.visits = 1

        done = 0
        working = board.copy()
        for _ in range(total):
            if deadline is not None and time.perf_counter() > deadline:
                break
            self._simulate(root, working)
            root.visits += 1  # the root has no parent to do it for it
            done += 1

        visits = {m: c.visits for m, c in root.children.items()}
        if sum(visits.values()) == 0:
            # Budget ran out before any simulation finished; fall back to
            # the prior, which is the one thing already computed.
            best = max(root.children.items(), key=lambda kv: kv[1].prior)[0]
        else:
            best = max(visits, key=visits.get)
        return MCTSResult(
            move=best,
            visits=visits,
            value=root.q if root.visits > 1 else root_value,
            simulations=done,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def choose(
        self,
        board: chess.Board,
        temperature: float | None = None,
        budget_ms: float | None = None,
    ) -> MoveChoice:
        """Drop-in for `NetEngine.choose`, so the bots can hold either."""
        result = self.search(board, budget_ms=budget_ms)
        moves, probs = result.policy(temperature=0.0 if temperature is None else temperature)
        if temperature and temperature > 0:
            pick = int(np.random.choice(len(moves), p=probs))
        else:
            pick = int(np.argmax(probs))
        total = max(sum(result.visits.values()), 1)
        return MoveChoice(
            move=moves[pick],
            value=float(np.clip(result.value, -1.0, 1.0)),
            confidence=result.visits[moves[pick]] / total,
            considered=len(moves),
        )

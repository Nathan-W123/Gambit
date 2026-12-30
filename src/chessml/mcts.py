"""Monte Carlo tree search, PUCT flavour -- the AlphaZero shape.

Two reasons this exists alongside `chessml.search`:

**It suits this kind of net.** Alpha-beta wants a fast, sharp evaluation
and gets its strength from depth. A policy/value net gives the opposite: a
slow but well-informed evaluation, and a prior that says which moves are
worth looking at. MCTS spends its budget where the prior and the returned
values agree there is something to find, and unlike a fixed-width
alpha-beta it never rules a move out for good.

**It is what self-play learns from.** A search that returns only a best
move teaches almost nothing -- one move index per position. MCTS returns
*visit counts*, a full distribution over moves that encodes how close the
alternatives were.

Four things turn the textbook version into one that is strong per
millisecond:

- **Leaf batching.** Several leaves are collected per forward pass, kept
  apart by a virtual loss, because a batch costs far less than the same
  positions one at a time.
- **First-play urgency.** An unvisited move is assumed slightly worse than
  its parent, not a dead draw. Scoring it 0 sends the search chasing every
  legal move whenever the position is already bad.
- **Proven results.** Checkmates propagate exactly up the tree instead of
  being averaged in with everything else.
- **Tree reuse.** `choose` keeps the subtree for the position actually
  reached, so thinking done last move is not thrown away.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import chess
import numpy as np

from .base import MoveChoice, NetEngine
from .encoding import encode_position, legal_move_indices


@dataclass
class MCTSConfig:
    # Used when a search is given neither a simulation count nor a budget.
    simulations: int = 200
    # Exploration weight. Higher trusts the prior less and spreads visits
    # wider; 1.5 is the usual starting point for chess.
    c_puct: float = 1.5
    # How far below its parent an unvisited move is assumed to be, scaled by
    # how much of the prior has already been explored.
    fpu_reduction: float = 0.3
    # Leaves evaluated per forward pass.
    batch_size: int = 8
    # Root noise, used in self-play only: without it every game from the
    # same position is identical and the net learns nothing new.
    dirichlet_alpha: float = 0.3
    dirichlet_weight: float = 0.25
    # Plies to sample moves for before switching to the most-visited move.
    # Sampling early diversifies openings; playing greedily later keeps the
    # game's result an honest signal about the position.
    temperature_moves: int = 30
    temperature: float = 1.0
    # Let `choose` carry its tree from one move to the next.
    reuse_tree: bool = True


class Node:
    """A position. Edge statistics live in arrays on the parent, so an
    expansion allocates four arrays rather than thirty-odd objects.

    `edge_w` holds value sums from this node's mover's point of view.
    `proven` is an exact result from the mover's view (None if unknown) and
    `distance` the plies to it, so faster mates are preferred.
    """

    __slots__ = ("moves", "prior", "edge_n", "edge_w", "children", "value", "proven", "distance", "pending")

    def __init__(self):
        self.moves: list | None = None
        self.prior = self.edge_n = self.edge_w = None
        self.children: list | None = None
        self.value = 0.0
        self.proven: float | None = None
        self.distance = 0
        self.pending = False

    @property
    def expanded(self) -> bool:
        return self.moves is not None

    @property
    def visits(self) -> int:
        return int(self.edge_n.sum()) if self.expanded else 0

    @property
    def q(self) -> float:
        """Mean value from the mover's view, counting the node's own
        evaluation as one visit."""
        if self.proven is not None:
            return self.proven
        if not self.expanded:
            return self.value
        return float((self.edge_w.sum() + self.value) / (self.edge_n.sum() + 1))

    def expand(self, moves: list, prior: np.ndarray, value: float) -> None:
        self.moves = moves
        self.prior = prior
        self.edge_n = np.zeros(len(moves))
        self.edge_w = np.zeros(len(moves))
        self.children = [None] * len(moves)
        self.value = value


@dataclass
class MCTSResult:
    move: chess.Move
    visits: dict  # move -> visit count
    value: float  # root value estimate, from the mover's point of view
    simulations: int
    elapsed_ms: float

    def policy(self, temperature: float = 1.0) -> tuple[list, np.ndarray]:
        """Moves and their search probabilities -- the training target.

        Temperature 0 collapses onto the chosen move; 1 returns the visit
        distribution as-is.
        """
        moves = list(self.visits)
        counts = np.array([self.visits[m] for m in moves], dtype=np.float64)
        if temperature <= 0:
            probs = np.zeros_like(counts)
            probs[moves.index(self.move)] = 1.0
            return moves, probs
        if counts.sum() == 0:
            return moves, np.full(len(moves), 1.0 / max(len(moves), 1))
        scaled = counts ** (1.0 / temperature)
        return moves, scaled / scaled.sum()


def terminal_value(board: chess.Board) -> float | None:
    """Game-over value from the side to move's point of view, else None."""
    if board.is_checkmate():
        return -1.0
    if board.is_stalemate() or _is_drawn(board, repetitions=3):
        return 0.0
    return None


def _is_drawn(board: chess.Board, repetitions: int) -> bool:
    return (
        board.halfmove_clock >= 100
        or board.is_insufficient_material()
        # A position cannot recur until four reversible plies have passed,
        # and is_repetition replays the move stack, so check that first.
        or (board.halfmove_clock >= 4 and board.is_repetition(repetitions))
    )


class MCTSEngine:
    """PUCT search over the policy/value net. Drop-in for `NetEngine.choose`."""

    timed = True  # `choose` accepts budget_ms

    def __init__(self, policy: NetEngine, config: MCTSConfig | None = None):
        self.policy = policy
        self.config = config or MCTSConfig()
        self._root: Node | None = None
        self._root_board: chess.Board | None = None
        # Pay the backend's lazy initialisation now, not on the clock.
        probe = encode_position(chess.Board())
        self.policy.evaluate_batch(probe[None])
        self.policy.evaluate_batch(np.stack([probe] * max(self.config.batch_size, 1)))

    # -- expansion and selection ----------------------------------------

    def _evaluate(self, leaves: list) -> list[float]:
        """Expand every (node, moves, indices, encoded) leaf in one pass."""
        logits, values = self.policy.evaluate_batch(np.stack([leaf[3] for leaf in leaves]))
        out = []
        for (node, moves, indices, _), row, value in zip(leaves, logits, values):
            masked = row[indices].astype(np.float64)
            prior = np.exp(masked - masked.max())
            prior /= prior.sum()
            node.expand(moves, prior, float(value))
            node.pending = False
            out.append(float(value))
        return out

    def _select(self, node: Node) -> int:
        n, w = node.edge_n, node.edge_w
        total = n.sum()
        seen = n > 0
        parent_q = (w.sum() + node.value) / (total + 1)
        fpu = parent_q - self.config.fpu_reduction * math.sqrt(node.prior[seen].sum())
        q = np.where(seen, w / np.maximum(n, 1), fpu)
        score = q + self.config.c_puct * node.prior * math.sqrt(max(total, 1)) / (1 + n)
        pick = int(score.argmax())
        child = node.children[pick]
        if child is not None and child.proven is not None and child.proven > 0:
            # The best-scoring move is known to lose by force. Look for one
            # that is not; if there is none it makes no difference.
            for i in np.argsort(-score):
                other = node.children[i]
                if other is None or other.proven is None or other.proven <= 0:
                    return int(i)
        return pick

    @staticmethod
    def _winning_edge(node: Node) -> int | None:
        """The fastest move to a position already proven lost for the opponent."""
        if node.proven != 1.0:
            return None
        won = [
            (c.distance, i) for i, c in enumerate(node.children) if c is not None and c.proven == -1.0
        ]
        return min(won)[1] if won else None

    @staticmethod
    def _prove(node: Node, child: Node) -> None:
        """Update `node`'s proven status after `child`'s became known."""
        if child.proven == -1.0:
            if node.proven != 1.0 or child.distance + 1 < node.distance:
                node.proven, node.distance = 1.0, child.distance + 1
        elif node.proven is None and all(c is not None and c.proven is not None for c in node.children):
            best = max(-c.proven for c in node.children)
            node.proven = best + 0.0
            same = [c.distance for c in node.children if -c.proven == best]
            node.distance = 1 + (max(same) if best < 0 else min(same))

    def _backup(self, path: list, value: float) -> None:
        """Credit `value` (from the leaf mover's view) up to the root,
        replacing the virtual losses laid down on the way in."""
        for node, i in reversed(path):
            value = -value
            node.edge_w[i] += value + 1.0  # +1 removes the virtual loss
            child = node.children[i]
            if child.proven is not None:
                self._prove(node, child)

    def _descend(self, root: Node, board: chess.Board):
        """Walk to a leaf. Returns (path, leaf, payload): payload is the
        position to evaluate, None when the value is already exact, or
        False when the leaf is already waiting in this batch."""
        node, path = root, []
        while True:
            if path and node.proven is not None:
                payload = None
                break
            if node.pending:
                payload = False
                break
            if not node.expanded:
                moves, indices = legal_move_indices(board)
                if not moves:
                    node.proven = -1.0 if board.is_check() else 0.0
                    payload = None
                # Two-fold, not three: a line that can repeat once can
                # repeat again, so the search should already call it drawn.
                elif _is_drawn(board, repetitions=2):
                    node.proven = 0.0
                    payload = None
                else:
                    payload = (node, moves, indices, encode_position(board))
                    node.pending = True
                break
            i = self._winning_edge(node)
            if i is None:
                i = self._select(node)
            if node.children[i] is None:
                node.children[i] = Node()
            node.edge_n[i] += 1
            node.edge_w[i] -= 1.0  # virtual loss, undone by _backup
            path.append((node, i))
            board.push(node.moves[i])
            node = node.children[i]
        for _ in path:
            board.pop()
        return path, node, payload

    def _run_batch(self, root: Node, board: chess.Board, limit: int) -> int:
        """Gather and score up to `limit` simulations. Returns how many."""
        done, paths, leaves = 0, [], []
        while done < limit:
            path, node, payload = self._descend(root, board)
            if payload is False:
                # The tree is too narrow to fill the batch: undo and go.
                for parent, i in path:
                    parent.edge_n[i] -= 1
                    parent.edge_w[i] += 1.0
                break
            done += 1
            if payload is None:
                self._backup(path, node.proven)
            else:
                paths.append(path)
                leaves.append(payload)
        if leaves:
            for path, value in zip(paths, self._evaluate(leaves)):
                self._backup(path, value)
        return done

    # -- public API ------------------------------------------------------

    def _reused_root(self, board: chess.Board) -> Node | None:
        """The subtree for `board`, if it follows from the last search."""
        previous, node = self._root_board, self._root
        if previous is None or node is None:
            return None
        played = board.move_stack[len(previous.move_stack):]
        if len(played) > 4 or board.move_stack[: len(previous.move_stack)] != previous.move_stack:
            return None
        walked = previous.copy()
        for move in played:
            if node is None or not node.expanded or move not in node.moves:
                return None
            node = node.children[node.moves.index(move)]
            walked.push(move)
        if node is None or not node.expanded or walked.fen() != board.fen():
            return None
        return node

    def search(
        self,
        board: chess.Board,
        simulations: int | None = None,
        add_noise: bool = False,
        budget_ms: float | None = None,
        reuse: bool = False,
    ) -> MCTSResult:
        """Search until `simulations` or `budget_ms` runs out, whichever is
        first. A budget on its own is not capped by the configured default."""
        if not any(board.legal_moves):
            raise ValueError("no legal moves in this position")

        started = time.perf_counter()
        deadline = started + budget_ms / 1000.0 if budget_ms is not None else None
        if simulations is None:
            simulations = self.config.simulations if deadline is None else 10**9

        root = self._reused_root(board) if reuse else None
        if root is None:
            root = Node()
            moves, indices = legal_move_indices(board)
            self._evaluate([(root, moves, indices, encode_position(board))])
        if add_noise and len(root.moves) > 1:
            noise = np.random.dirichlet([self.config.dirichlet_alpha] * len(root.moves))
            weight = self.config.dirichlet_weight
            root.prior = (1 - weight) * root.prior + weight * noise

        done, slowest = 0, 0.0
        working = board.copy()
        while done < simulations:
            if deadline is not None:
                now = time.perf_counter()
                # Stop if another batch would overrun, or cannot matter.
                if now + slowest > deadline or root.proven is not None or len(root.moves) == 1:
                    break
                if done and self._settled(root, done, now - started, deadline - now):
                    break
            else:
                now = 0.0
            done += self._run_batch(root, working, min(self.config.batch_size, simulations - done))
            if deadline is not None:
                slowest = max(slowest, time.perf_counter() - now)

        if reuse:
            self._root, self._root_board = root, board.copy()
        return MCTSResult(
            move=root.moves[self._best_edge(root)],
            visits={m: int(n) for m, n in zip(root.moves, root.edge_n)},
            value=root.q,
            simulations=done,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def _settled(root: Node, done: int, elapsed: float, remaining: float) -> bool:
        """True once the runner-up cannot catch up in the time left."""
        if len(root.edge_n) < 2:
            return True
        second, first = np.partition(root.edge_n, -2)[-2:]
        return first - second > done / max(elapsed, 1e-6) * remaining

    def _best_edge(self, root: Node) -> int:
        won = self._winning_edge(root)
        if won is not None:
            return won
        lost = np.array([c is not None and c.proven == 1.0 for c in root.children])
        if lost.all():  # mated whatever we do: hold out as long as possible
            return int(np.argmax([c.distance for c in root.children]))
        # Prior breaks ties, and decides outright if nothing was visited.
        return int(np.where(lost, -1.0, root.edge_n + root.prior).argmax())

    def choose(
        self,
        board: chess.Board,
        temperature: float | None = None,
        budget_ms: float | None = None,
    ) -> MoveChoice:
        """Drop-in for `NetEngine.choose`, so the bots can hold either."""
        result = self.search(board, budget_ms=budget_ms, reuse=self.config.reuse_tree)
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

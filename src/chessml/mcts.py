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

Five things turn the textbook version into one that is strong per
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
- **Evaluation cache.** A position met again by another move order takes its
  evaluation from memory rather than from the net.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import chess
import numpy as np

from .base import MoveChoice, NetEngine
from .encoding import encode_keys, encode_position, legal_moves_and_indices, position_key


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
    # Net evaluations to remember, about 1 kB each. 0 switches it off.
    cache_size: int = 20_000


class Node:
    """A position. Edge statistics live in lists on the parent, so a leaf
    that is never searched further allocates none at all: `open` makes them
    the first time a move is selected.

    They are plain lists because selection reads a handful of entries, which
    numpy is slow at. `w` holds value sums from this node's mover's point of
    view. `total`, `total_w` and `seen_prior` are running sums over the
    visited edges. `proven` is an exact result from the mover's view (None if
    unknown) and `distance` the plies to it, so faster mates are preferred.
    """

    __slots__ = (
        "key", "moves", "children", "value", "proven", "distance", "pending",
        "n", "w", "p", "seen", "unseen", "total", "total_w", "seen_prior", "_prior",
    )  # fmt: skip

    def __init__(self):
        self.key: tuple | None = None  # position_key, to return here without replaying moves
        self.moves: list | None = None
        self.children: list | tuple = ()
        self.value = 0.0
        self.proven: float | None = None
        self.distance = 0
        self.pending = False
        self.n = self.w = self.p = None
        self.total, self.total_w = 0, 0.0

    @property
    def expanded(self) -> bool:
        return self.moves is not None

    @property
    def visits(self) -> int:
        return self.total

    @property
    def q(self) -> float:
        """Mean value from the mover's view, counting the node's own
        evaluation as one visit."""
        if self.proven is not None:
            return self.proven
        return (self.total_w + self.value) / (self.total + 1)

    @property
    def edge_n(self) -> np.ndarray:
        return np.array(self.n, dtype=np.float64) if self.n else np.zeros(len(self.moves))

    @property
    def edge_w(self) -> np.ndarray:
        return np.array(self.w) if self.w else np.zeros(len(self.moves))

    @property
    def prior(self) -> np.ndarray:
        return self._prior

    @prior.setter
    def prior(self, prior: np.ndarray) -> None:
        self._prior = prior
        if self.n is not None:
            self._rank()

    def expand(self, moves: list, prior: np.ndarray, value: float) -> None:
        # Shared with the evaluation cache: replace these, never edit them.
        self.moves = moves
        self._prior = prior
        self.value = value

    def open(self) -> None:
        size = len(self.moves)
        self.children = [None] * size
        self.n, self.w = [0] * size, [0.0] * size
        self._rank()

    def _rank(self) -> None:
        self.p = p = self._prior.tolist()
        n = self.n
        self.seen = [i for i, visits in enumerate(n) if visits]
        self.seen_prior = math.fsum(p[i] for i in self.seen)
        # Unvisited edges, best prior last; the lower index wins a tie.
        self.unseen = sorted((i for i in reversed(range(len(n))) if not n[i]), key=p.__getitem__)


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


def _history(board: chess.Board) -> list:
    """Placements a search from `board` could repeat, oldest first and ending
    with `board` itself. None marks one that cannot recur because it had an
    en passant capture on offer."""
    walker, seen = board.copy(), []
    for _ in range(board.halfmove_clock + 1):
        placement = position_key(walker)[0]
        # Rights a FEN claims but the kings and rooks do not support.
        placement = (*placement[:8], walker.clean_castling_rights(), walker.turn)
        seen.append(None if walker.has_legal_en_passant() else placement)
        if not walker.move_stack:
            break
        walker.pop()
    return seen[::-1]


def _repeats(key: tuple, path: list, history: list) -> bool:
    """Whether the position `key` at the end of `path` has occurred before.
    The same answer as `is_repetition(2)`, without replaying any moves."""
    placement, clock, depth = key[0], key[2], len(path)
    # The same side is to move every second ply, and only the plies since
    # the last capture or pawn move can match.
    for back in range(4, clock + 1, 2):
        if back < depth:
            node = path[-back][0]
            if node.key[0] == placement:
                ep = node.key[1]
                return ep is None or not any(
                    m.to_square == ep and node.key[0][0] >> m.from_square & 1 for m in node.moves
                )
        elif back - depth >= len(history):
            break
        elif history[depth - back - 1] == placement:
            return True
    return False


class EvalCache:
    """The most recent net evaluations, as (moves, prior, value) by position.

    Two halves: when the young one fills up it becomes the old one and what
    was old is dropped. Anything still in use is moved back to the young half
    on the way, which is most of what a true LRU gives for one dict lookup.
    """

    def __init__(self, size: int):
        self.half = size // 2
        self.young: dict = {}
        self.old: dict = {}

    def get(self, key: tuple) -> tuple | None:
        found = self.young.get(key)
        if found is None and self.old:
            found = self.old.get(key)
            if found is not None:
                self.put(key, found)
        return found

    def put(self, key: tuple, entry: tuple) -> None:
        if len(self.young) >= self.half:
            if not self.half:
                return
            self.young, self.old = {}, self.young
        self.young[key] = entry

    def clear(self) -> None:
        self.young, self.old = {}, {}


class MCTSEngine:
    """PUCT search over the policy/value net. Drop-in for `NetEngine.choose`."""

    timed = True  # `choose` accepts budget_ms

    def __init__(self, policy: NetEngine, config: MCTSConfig | None = None):
        self.policy = policy
        self.config = config or MCTSConfig()
        self._root: Node | None = None
        self._root_board: chess.Board | None = None
        self._cache = EvalCache(self.config.cache_size)
        self._cached_policy = policy
        # Pay the backend's lazy initialisation now, not on the clock.
        probe = encode_position(chess.Board())
        self.policy.evaluate_batch(probe[None])
        self.policy.evaluate_batch(np.stack([probe] * max(self.config.batch_size, 1)))

    # -- expansion and selection ----------------------------------------

    def _evaluate(self, leaves: list) -> list[float]:
        """Expand every (node, moves, indices, cached) leaf in one pass. Only
        positions the cache does not already hold go to the net."""
        fresh: dict = {}
        for node, moves, indices, cached in leaves:
            if cached is None:
                fresh.setdefault(node.key, (moves, indices))
        if fresh:
            logits, values = self.policy.evaluate_batch(encode_keys(list(fresh)))
            # One softmax pass over the legal moves of the whole batch.
            sizes = [len(moves) for moves, _ in fresh.values()]
            rows = np.repeat(np.arange(len(sizes)), sizes)
            columns = np.array([i for _, indices in fresh.values() for i in indices], dtype=np.int64)
            starts = np.cumsum([0] + sizes[:-1])
            masked = logits[rows, columns].astype(np.float64)
            priors = np.exp(masked - np.maximum.reduceat(masked, starts)[rows])
            priors /= np.add.reduceat(priors, starts)[rows]
            start = 0
            for (key, (moves, _)), size, value in zip(fresh.items(), sizes, values.tolist()):
                fresh[key] = entry = (moves, priors[start : start + size], value)
                self._cache.put(key, entry)
                start += size
        out = []
        for node, _, _, cached in leaves:
            node.expand(*(cached or fresh[node.key]))
            node.pending = False
            out.append(node.value)
        return out

    def _select(self, node: Node) -> int:
        """The edge with the highest PUCT score, the lowest index on a tie.

        Unvisited edges share one assumed value, so among them the best prior
        wins and only visited edges have to be scored one by one.
        """
        n, w, p, total = node.n, node.w, node.p, node.total
        c_puct = self.config.c_puct
        spread = math.sqrt(total or 1)
        best, pick = -math.inf, -1
        for i in node.seen:
            visits = n[i]
            score = w[i] / visits + c_puct * p[i] * spread / (1 + visits)
            if score > best or (score == best and i < pick):
                best, pick = score, i
        unseen = node.unseen
        if unseen:
            parent_q = (node.total_w + node.value) / (total + 1)
            fpu = parent_q - self.config.fpu_reduction * math.sqrt(node.seen_prior)
            top = unseen[-1]
            score = fpu + c_puct * p[top] * spread
            if score >= best:
                # Priors too small to register all score the same.
                for i in reversed(unseen):
                    if fpu + c_puct * p[i] * spread != score:
                        break
                    top = min(top, i)
                if score > best or top < pick:
                    pick = top
        child = node.children[pick]
        if child is not None and child.proven is not None and child.proven > 0:
            return self._select_unproven(node, pick)
        return pick

    def _select_unproven(self, node: Node, pick: int) -> int:
        """The best-scoring move is known to lose by force. Look for one
        that is not; if there is none it makes no difference."""
        n, w = node.edge_n, node.edge_w
        parent_q = (node.total_w + node.value) / (node.total + 1)
        fpu = parent_q - self.config.fpu_reduction * math.sqrt(node.seen_prior)
        q = np.where(n > 0, w / np.maximum(n, 1), fpu)
        score = q + self.config.c_puct * node.prior * math.sqrt(node.total or 1) / (1 + n)
        for i in np.argsort(-score).tolist():
            other = node.children[i]
            if other is None or other.proven is None or other.proven <= 0:
                return i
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
            credit = value + 1.0  # +1 removes the virtual loss
            node.w[i] += credit
            node.total_w += credit
            child = node.children[i]
            if child.proven is not None:
                self._prove(node, child)

    def _descend(self, root: Node, board: chess.Board, history: list):
        """Walk to a leaf. Returns (path, leaf, payload): payload is the
        position to evaluate, None when the value is already exact, or
        False when the leaf is already waiting in this batch."""
        node, path = root, []
        while True:
            if path and node.proven is not None:
                return path, node, None
            if node.pending:
                return path, node, False
            if node.moves is None:
                return path, node, self._reach(node, path, board, history)
            if node.n is None:
                node.open()
            i = self._winning_edge(node) if node.proven == 1.0 else None
            if i is None:
                i = self._select(node)
            visits = node.n[i]
            if not visits:
                if node.unseen[-1] == i:
                    node.unseen.pop()
                else:
                    node.unseen.remove(i)
                node.seen.append(i)
                node.seen_prior += node.p[i]
            node.n[i] = visits + 1
            node.w[i] -= 1.0  # virtual loss, undone by _backup
            node.total += 1
            node.total_w -= 1.0
            path.append((node, i))
            child = node.children[i]
            if child is None:
                child = node.children[i] = Node()
            node = child

    def _reach(self, node: Node, path: list, board: chess.Board, history: list) -> tuple | None:
        """First visit to `node`: settle it if the game is over there, else
        return what `_evaluate` needs to expand it."""
        # Set the parent up directly rather than replaying the whole path.
        parent, i = path[-1]
        placement, board.ep_square, board.halfmove_clock, _ = parent.key
        (
            board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
            white, black, board.castling_rights, board.turn,
        ) = placement  # fmt: skip
        board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK] = white, black
        board.occupied, board.promoted = white | black, 0

        board.push(parent.moves[i])
        try:
            key = position_key(board)
            cached = self._cache.get(key)
            moves = indices = None
            if cached is None:
                moves, indices = legal_moves_and_indices(board)
                if not moves:
                    node.proven = -1.0 if board.is_check() else 0.0
                    return None
                if board.halfmove_clock >= 100 or (
                    not (board.pawns | board.rooks | board.queens) and board.is_insufficient_material()
                ):
                    node.proven = 0.0
                    return None
            # Two-fold, not three: a line that can repeat once can repeat
            # again, so the search should already call it drawn. This depends
            # on the path, so it is checked for a cached position too.
            if board.halfmove_clock >= 4 and _repeats(key, path, history):
                node.proven = 0.0
                return None
            node.key = key
            node.pending = True
            return node, moves, indices, cached
        finally:
            board.pop()

    def _run_batch(self, root: Node, board: chess.Board, history: list, limit: int) -> int:
        """Gather and score up to `limit` simulations. Returns how many."""
        done, paths, leaves = 0, [], []
        while done < limit:
            path, node, payload = self._descend(root, board, history)
            if payload is False:
                # The tree is too narrow to fill the batch: undo and go. The
                # waiting leaf was reached this way before, so every edge
                # keeps at least that visit and stays in `seen`.
                for parent, i in path:
                    parent.n[i] -= 1
                    parent.w[i] += 1.0
                    parent.total -= 1
                    parent.total_w += 1.0
                break
            done += 1
            if payload is None:
                self._backup(path, node.proven)
            else:
                # A cached leaf waits for the batch like any other, so the
                # cache cannot change the order in which the tree grows.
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
            if node is None or not node.children or move not in node.moves:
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

        if self.policy is not self._cached_policy:
            self._cache.clear()
            self._cached_policy = self.policy
        root = self._reused_root(board) if reuse else None
        if root is None:
            root = Node()
            root.key = position_key(board)
            cached = self._cache.get(root.key)
            self._evaluate([(root, *legal_moves_and_indices(board), cached)])
        if root.n is None:
            root.open()
        if add_noise and len(root.moves) > 1:
            noise = np.random.dirichlet([self.config.dirichlet_alpha] * len(root.moves))
            weight = self.config.dirichlet_weight
            root.prior = (1 - weight) * root.prior + weight * noise

        done, slowest = 0, 0.0
        working, history = board.copy(), _history(board)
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
            done += self._run_batch(root, working, history, min(self.config.batch_size, simulations - done))
            if deadline is not None:
                slowest = max(slowest, time.perf_counter() - now)

        if reuse:
            self._root, self._root_board = root, board.copy()
        return MCTSResult(
            move=root.moves[self._best_edge(root)],
            visits=dict(zip(root.moves, root.n)),
            value=root.q,
            simulations=done,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def _settled(root: Node, done: int, elapsed: float, remaining: float) -> bool:
        """True once the runner-up cannot catch up in the time left."""
        if len(root.n) < 2:
            return True
        second, first = sorted(root.n)[-2:]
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

"""Opening book and endgame tablebases in front of any player.

The two places a small net loses points it should not: openings it half
remembers, and won endings it cannot convert. Both have exact or near-exact
answers on disk, so look those up first and only think when there is none.

Tablebases are consulted at the root only; the search itself never probes.
Must stay free of torch, like everything the ONNX path reaches.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import chess
import chess.polyglot
import chess.syzygy

from .base import MoveChoice

# Outcome of a root move for the side playing it, best first. "Late" means
# the result is real but the 50-move counter probably turns it into a draw.
MATE, WIN, LATE_WIN, DRAW, LATE_LOSS, LOSS = 3, 2, 1, 0, -1, -2

# One short of 100, because DTZ values may be off by one.
FIFTY_MOVE_PLIES = 99


def rank_move(board: chess.Board, move: chess.Move, tables) -> tuple[int, int, int]:
    """(outcome, progress, tie-break) of `move`; larger is better.

    Raises KeyError if a table it needs is missing.
    """
    zeroing = board.is_zeroing(move)
    board.push(move)
    try:
        if board.is_checkmate():
            return MATE, 0, 0
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.halfmove_clock >= 100
            or board.is_repetition(3)
        ):
            return DRAW, 0, 0
        dtz = -tables.probe_dtz(board)  # probed for the opponent, who is to move
        if dtz == 0:
            return DRAW, 0, 0
        in_time = board.halfmove_clock + abs(dtz) <= FIFTY_MOVE_PLIES
        if dtz < 0:  # lost: hold out as long as possible
            return (LOSS if in_time else LATE_LOSS), -dtz, 0
        # Won: a capture or pawn move is progress in itself. Between several,
        # take the one whose next phase is shortest (so promote to a queen).
        return (WIN if in_time else LATE_WIN), (0 if zeroing else -dtz), -dtz
    finally:
        board.pop()


class BookPlayer:
    """Plays from the tables or the book when it can, else asks `inner`."""

    timed = True  # `choose` accepts budget_ms, whatever `inner` does

    def __init__(
        self,
        inner,
        book: chess.polyglot.MemoryMappedReader | None = None,
        tables=None,
        max_pieces: int = 5,
        best: bool = False,
        rng: random.Random | None = None,
    ):
        self.inner = inner
        self.book = book
        self.tables = tables
        self.max_pieces = max_pieces
        self.best = best  # always the top book move, rather than by weight
        self.rng = rng or random.Random()

    def choose(self, board: chess.Board, budget_ms: float | None = None) -> MoveChoice:
        ranked = self._tablebase_ranks(board)
        if ranked:
            outcome = max(ranked.values())[0]
            if outcome != DRAW:
                return self._from_tables(ranked, outcome)
            # Every drawing move looks alike to the tables. Let the player
            # pick the one that sets problems, and only stop it losing.
            choice = self._ask_inner(board, budget_ms)
            if ranked[choice.move][0] == DRAW:
                return choice
            return self._from_tables(ranked, outcome)
        return self._from_book(board) or self._ask_inner(board, budget_ms)

    def _ask_inner(self, board: chess.Board, budget_ms: float | None) -> MoveChoice:
        if budget_ms is not None and getattr(self.inner, "timed", False):
            return self.inner.choose(board, budget_ms=budget_ms)
        return self.inner.choose(board)

    def _tablebase_ranks(self, board: chess.Board) -> dict[chess.Move, tuple[int, int, int]]:
        """Every legal move ranked, or nothing if any of them cannot be."""
        if (
            self.tables is None
            or chess.popcount(board.occupied) > self.max_pieces
            or board.castling_rights
        ):
            return {}
        try:
            return {move: rank_move(board, move, self.tables) for move in board.legal_moves}
        except (LookupError, OSError):  # a table is missing, or cut short on disk
            return {}

    @staticmethod
    def _from_tables(ranked: dict, outcome: int) -> MoveChoice:
        value = 1.0 if outcome >= WIN else -1.0 if outcome == LOSS else 0.0
        return MoveChoice(max(ranked, key=ranked.get), value, 1.0, len(ranked))

    def _from_book(self, board: chess.Board) -> MoveChoice | None:
        if self.book is None:
            return None
        entries = [e for e in self.book.find_all(board) if not self._repeats(board, e.move)]
        if not entries:
            return None
        weights = [e.weight for e in entries]
        if self.best:
            entry = max(entries, key=lambda e: e.weight)
        else:
            entry = self.rng.choices(entries, weights)[0]
        return MoveChoice(
            entry.move, 0.0, entry.weight / sum(weights), board.legal_moves.count()
        )

    @staticmethod
    def _repeats(board: chess.Board, move: chess.Move) -> bool:
        """Whether `move` lets the opponent claim a threefold at once."""
        board.push(move)
        try:
            return board.can_claim_threefold_repetition()
        finally:
            board.pop()


def with_book(
    player,
    book: Path | None = None,
    syzygy: Path | None = None,
    best: bool = False,
    rng: random.Random | None = None,
):
    """Wrap `player` with whichever of the two is given; neither, no wrapper."""
    if book is None and syzygy is None:
        return player
    reader = chess.polyglot.open_reader(book) if book is not None else None
    tables, max_pieces = None, 0
    if syzygy is not None:
        tables = chess.syzygy.open_tablebase(syzygy)
        # File names spell out the pieces: KRPvKR is five and a "v".
        max_pieces = max((len(f.stem) - 1 for f in Path(syzygy).glob("*.rtbw")), default=0)
        if not max_pieces:
            print(f"no syzygy tables in {syzygy}, playing without", file=sys.stderr)
    return BookPlayer(player, reader, tables, max_pieces, best, rng)

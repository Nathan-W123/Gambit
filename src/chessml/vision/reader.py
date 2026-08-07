"""Turns a live screen region into `chess.Board` state.

Pure computer vision only tells you what pieces sit where *right now* -- it
cannot tell you castling rights, en-passant rights, or disambiguate two
visually similar outcomes (a captured pawn disappearing could be a normal
capture or en passant; a pawn reaching the back rank could have promoted to
any piece). All of that is recovered the same way the rest of this project
avoids reinventing chess rules: keep one canonical `chess.Board`, and
whenever the screen changes, try every legal move from the current position
and see which one's resulting piece placement matches what the screen now
shows. Exactly one should.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import chess
import numpy as np

from .board import BoardRegion
from .capture import ScreenCapture
from .templates import PieceTemplates, to_gray  # noqa: F401  (to_gray re-exported)


def read_raw_board(rgb: np.ndarray, region: BoardRegion, templates: PieceTemplates) -> dict[int, str | None]:
    gray = to_gray(rgb)
    return {
        square: templates.classify(gray, region, chess.square_file(square), chess.square_rank(square))
        for square in chess.SQUARES
    }


def board_placement(board: chess.Board) -> dict[int, str | None]:
    return {sq: (piece.symbol() if (piece := board.piece_at(sq)) else None) for sq in chess.SQUARES}


def match_move(board: chess.Board, raw: dict[int, str | None]) -> chess.Move | None:
    """Which legal move from `board`, if any, produces the placement in `raw`.

    This is what resolves castling (rook + king both move), en passant (a
    pawn disappears from a square neither endpoint of the move), and
    promotion (the visible piece at the destination picks the promotion
    type) -- all for free, from python-chess's own legal move list.
    """
    seq = match_moves(board, raw, max_plies=1)
    return seq[0] if seq else None


def match_moves(
    board: chess.Board,
    raw: dict[int, str | None],
    max_plies: int = 1,
    max_mismatches: int = 1,
    prefer: chess.Move | None = None,
) -> list[chess.Move] | None:
    """Which legal move *sequence* (up to max_plies) leads from `board` to
    the placement in `raw`.

    Multi-ply matching exists because the screen can outrun the poll: a
    fast opponent replies within one polling interval, so the first stable
    frame after our move is already two plies ahead and matches no single
    legal move. Breadth-first, so the shortest matching sequence wins.

    A sequence whose result differs from `raw` on up to `max_mismatches`
    squares is accepted when it is the *unique* best fit at its ply depth.
    Sites decorate individual squares in ways calibration never saw -- the
    red glow under a checked king being the canonical one -- and a single
    decorated square must not stall recognition of an otherwise
    unambiguous move.

    Ambiguity (several sequences fitting equally well) rejects the frame
    rather than guessing -- unless `prefer` names the move the caller just
    played and exactly one tied sequence starts with it. The canonical tie:
    the moved piece's own destination square misreads, so every legal
    landing square of that piece explains the observation equally, and only
    the caller knows which one was intended.
    """
    frontier = [(board, [])]
    for _ in range(max_plies):
        best_count: int | None = None
        best_seqs: list[list[chess.Move]] = []
        upcoming = []
        for position, seq in frontier:
            for move in position.legal_moves:
                trial = position.copy(stack=False)
                trial.push(move)
                placement = board_placement(trial)
                mismatches = sum(1 for sq in chess.SQUARES if placement[sq] != raw[sq])
                if mismatches == 0:
                    return seq + [move]
                if mismatches <= max_mismatches:
                    if best_count is None or mismatches < best_count:
                        best_count, best_seqs = mismatches, [seq + [move]]
                    elif mismatches == best_count:
                        best_seqs.append(seq + [move])
                upcoming.append((trial, seq + [move]))
        candidates = best_seqs
        if prefer is not None and len(candidates) > 1:
            # The caller vouches for the first ply -- narrow ties to it.
            candidates = [s for s in candidates if s[0] == prefer]
        if len(candidates) == 1:
            seq = candidates[0]
            # More than one misread square is only acceptable when the
            # sequence is anchored by the move the caller knows it played;
            # unanchored guessing at that error level would desync games.
            if best_count <= 1 or (prefer is not None and seq[0] == prefer):
                return seq
        frontier = upcoming
    return None


@dataclass
class ScreenBoardReader:
    region: BoardRegion
    templates: PieceTemplates
    capture: ScreenCapture
    verbose: bool = True

    def _grab(self) -> tuple[np.ndarray, BoardRegion]:
        rgb = self.capture.grab((self.region.left, self.region.top, self.region.size, self.region.size))
        return rgb, BoardRegion(left=0, top=0, size=self.region.size, flipped=self.region.flipped)

    def raw_board(self) -> dict[int, str | None]:
        rgb, local = self._grab()
        return read_raw_board(rgb, local, self.templates)

    def learn_from(self, board: chess.Board, skip: set | None = None) -> list[str]:
        """Refine the templates against a position known to be correct.

        Costs one screen grab, taken while it is the opponent's turn
        anyway. See PieceTemplates.observe for why this matters more than
        it sounds: calibration only ever sees each piece on the square
        colours the starting position happens to put it on.
        """
        rgb, local = self._grab()
        learned = self.templates.observe(to_gray(rgb), local, board_placement(board), skip=skip)
        if learned and self.verbose:
            print(f"learned real templates for: {', '.join(learned)}", file=sys.stderr)
        return learned

    def wait_for_moves(self, board: chess.Board, timeout_s: float = 3600, poll_s: float = 0.03, max_plies: int = 1, prefer: chess.Move | None = None, max_mismatches: int = 1, stall_widen_s: float = 8.0) -> list[chess.Move]:
        """Block until the screen shows the result of a legal move sequence
        (up to max_plies) from `board`, and return that sequence. Used both
        for the opponent's moves and to confirm our own gestures landed --
        the latter with max_plies=2, because a fast opponent can reply
        before we ever see our own move alone on the board.
        """
        started = time.monotonic()
        deadline = started + timeout_s
        current = board_placement(board)
        previous: dict[int, str | None] | None = None
        reported: dict[int, str | None] | None = None
        tolerance = max_mismatches
        while time.monotonic() < deadline:
            # Widen what counts as a match the longer nothing does. A
            # position the reader gets several squares wrong would
            # otherwise stall the game forever, waiting for a clean read
            # that is never coming -- better to accept the best legal
            # explanation and carry on, since a wrong guess is corrected by
            # the next move that fails to fit.
            stalled_for = time.monotonic() - started
            widened = max_mismatches + min(int(stalled_for // stall_widen_s), 3)
            if widened != tolerance:
                tolerance = widened
                print(f"nothing matched for {stalled_for:.0f}s -- allowing up to "
                      f"{tolerance} misread squares", file=sys.stderr)
            raw = self.raw_board()
            # Only act on a placement seen on two consecutive polls. A single
            # frame can be a mid-drag or mid-animation state, and if such a
            # transient happens to look like the result of a legal sequence
            # (e.g. a piece gliding over a square it could have stopped on),
            # trusting it desyncs the tracked board -- the bot then plays on
            # as if the opponent had already replied. Real positions persist
            # across polls; artifacts don't.
            # Our own move needs no stability check: we know what we
            # played, so a frame showing exactly that position is the move
            # having landed, not a transient. A mid-gesture frame shows the
            # piece gone from its origin and not yet arrived, which matches
            # nothing. Skipping the second poll saves a poll interval plus
            # a board read on every move we make.
            if prefer is not None and raw != current:
                confident = match_moves(board, raw, max_plies=max_plies, prefer=prefer, max_mismatches=0)
                if confident and confident[0] == prefer:
                    return confident

            if raw != current and raw == previous:
                moves = match_moves(board, raw, max_plies=max_plies, prefer=prefer, max_mismatches=tolerance)
                if moves is not None:
                    if self.verbose:
                        trial = board.copy(stack=False)
                        for move in moves:
                            trial.push(move)
                        final = board_placement(trial)
                        overridden = [
                            chess.square_name(sq) for sq in chess.SQUARES if final[sq] != raw[sq]
                        ]
                        if overridden:
                            print(
                                f"accepted {' '.join(m.uci() for m in moves)} despite "
                                f"misread square(s): {', '.join(overridden)}",
                                file=sys.stderr,
                            )
                    return moves
                # Stable but matching nothing: that is what a template
                # misread looks like, so say which squares disagree.
                if self.verbose and raw != reported:
                    diffs = [
                        f"{chess.square_name(sq)}:{current[sq] or '.'}->{raw[sq] or '.'}"
                        for sq in chess.SQUARES
                        if raw[sq] != current[sq]
                    ]
                    print(
                        f"screen changed but matches no legal move ({', '.join(diffs[:8])}"
                        f"{', ...' if len(diffs) > 8 else ''})",
                        file=sys.stderr,
                    )
                    reported = raw
            previous = raw
            time.sleep(poll_s)
        raise TimeoutError("no legal move observed on screen before timeout")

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

import time
from dataclasses import dataclass

import chess
import numpy as np

from .board import BoardRegion
from .capture import ScreenCapture
from .templates import PieceTemplates, to_gray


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
    for move in board.legal_moves:
        trial = board.copy(stack=False)
        trial.push(move)
        if board_placement(trial) == raw:
            return move
    return None


@dataclass
class ScreenBoardReader:
    region: BoardRegion
    templates: PieceTemplates
    capture: ScreenCapture

    def raw_board(self) -> dict[int, str | None]:
        rgb = self.capture.grab((self.region.left, self.region.top, self.region.size, self.region.size))
        local = BoardRegion(left=0, top=0, size=self.region.size, flipped=self.region.flipped)
        return read_raw_board(rgb, local, self.templates)

    def wait_for_move(self, board: chess.Board, timeout_s: float = 3600, poll_s: float = 0.15) -> chess.Move:
        """Block until the screen shows the result of exactly one legal move
        from `board`. Used for both the opponent's moves and to confirm our
        own clicks actually landed.
        """
        deadline = time.monotonic() + timeout_s
        current = board_placement(board)
        while time.monotonic() < deadline:
            raw = self.raw_board()
            if raw != current:
                move = match_move(board, raw)
                if move is not None:
                    return move
                # A mid-drag frame or a misread square matches no legal move
                # -- keep polling rather than trusting it.
            time.sleep(poll_s)
        raise TimeoutError("no legal move observed on screen before timeout")

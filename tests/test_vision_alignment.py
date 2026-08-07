"""Grid-alignment tests.

Board location scores a checkerboard and tolerates a grid a few percent
too large -- the samples still land on the right squares. Recognition does
not tolerate it at all, and a live game calibrated on a stretched grid
read the starting position with rooks and knights on rank 3. These cover
the snap-to-grid step that runs before anything reads a square.
"""

from __future__ import annotations

import chess
import numpy as np

from chessml.vision.board import BoardRegion
from chessml.vision.templates import refine_to_startpos, startpos_alignment, to_gray
from tests.test_vision_templates import SQUARE_PX, _render_board

TRUE = BoardRegion(left=0, top=0, size=SQUARE_PX * 8)


def _canvas(pad: int = 40) -> tuple[np.ndarray, BoardRegion]:
    """A start position embedded in a larger screen, so a misaligned grid
    has real pixels to wander into rather than clipping."""
    img = _render_board(chess.Board())
    out = np.full((img.shape[0] + 2 * pad, img.shape[1] + 2 * pad, 3), 128.0)
    out[pad:-pad, pad:-pad, :] = img
    return to_gray(out), BoardRegion(left=pad, top=pad, size=SQUARE_PX * 8)


def test_alignment_peaks_at_the_true_grid():
    gray, truth = _canvas()

    aligned = startpos_alignment(gray, truth)

    for wrong in (
        BoardRegion(truth.left + 12, truth.top, truth.size),
        BoardRegion(truth.left, truth.top + 12, truth.size),
        BoardRegion(truth.left, truth.top, truth.size + 24),
        BoardRegion(truth.left, truth.top, truth.size - 24),
    ):
        assert aligned > startpos_alignment(gray, wrong), f"{wrong} scored at least as well"


def test_refine_recovers_an_oversized_grid():
    """The live case: located 616px when the board was ~596, which slid
    back-rank pieces into the rank above by the far edge."""
    gray, truth = _canvas()
    stretched = BoardRegion(truth.left - 6, truth.top - 6, truth.size + 20)

    fixed = refine_to_startpos(gray, stretched)

    assert abs(fixed.size - truth.size) <= 4
    assert abs(fixed.left - truth.left) <= 4
    assert abs(fixed.top - truth.top) <= 4


def test_refine_leaves_a_correct_grid_alone():
    gray, truth = _canvas()

    fixed = refine_to_startpos(gray, truth)

    assert abs(fixed.size - truth.size) <= 2
    assert abs(fixed.left - truth.left) <= 2
    assert abs(fixed.top - truth.top) <= 2


def test_a_misaligned_grid_scores_below_the_rejection_threshold():
    """Calibration refuses to proceed below MIN_ALIGNMENT rather than
    learning templates from a grid that straddles squares."""
    from chessml.bot.screen import MIN_ALIGNMENT

    gray, truth = _canvas()
    half_square = BoardRegion(truth.left, truth.top + SQUARE_PX // 2, truth.size)

    assert startpos_alignment(gray, truth) > MIN_ALIGNMENT
    assert startpos_alignment(gray, half_square) < MIN_ALIGNMENT

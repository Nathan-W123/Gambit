"""Locate a chessboard's pixel region on screen.

Works by geometry, not colour or theme: every chess UI renders an 8x8 grid
whose squares alternate in brightness, regardless of piece set or board
skin, so detection generalises across sites automatically. What does *not*
generalise this way is knowing which squares hold which pieces -- that needs
a calibration pass (see templates.py).

Detection leans on the same assumption calibration already makes: the board
is in the *starting position*. That matters twice over. Sampling the centre
of every square fails outright at the start position -- half the board has a
piece sitting dead-centre, which buries the light/dark alternation signal.
So the coarse search scores only the middle four ranks, which are always
empty at the start position and tolerate half-a-cell of misalignment, and
the refinement stages score all 64 squares via corner-inset samples, which
dodge piece art but demand near-exact alignment. Each stage's tolerance
covers the previous stage's error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoardRegion:
    """Pixel geometry of a located board, in screen coordinates."""

    left: int
    top: int
    size: int  # full board edge, pixels
    flipped: bool = False  # True if rank 8 is nearest the bottom of the screen

    @property
    def square_size(self) -> float:
        return self.size / 8

    def square_bbox(self, file: int, rank: int) -> tuple[int, int, int, int]:
        """(left, top, right, bottom) of one square; file/rank as in chess.square()."""
        col = file if not self.flipped else 7 - file
        row = (7 - rank) if not self.flipped else rank
        s = self.square_size
        x0 = self.left + col * s
        y0 = self.top + row * s
        return int(x0), int(y0), int(x0 + s), int(y0 + s)

    def square_center(self, file: int, rank: int) -> tuple[int, int]:
        x0, y0, x1, y1 = self.square_bbox(file, rank)
        return (x0 + x1) // 2, (y0 + y1) // 2


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    return rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114


_MIN_BOARD = 24  # below this a cell is under 3px and nothing samples reliably

# Parity of (row, col) across the full board and across rows 2-5 only.
_PARITY = (np.indices((8, 8)).sum(axis=0) % 2).ravel()
_PARITY_MID = ((np.indices((4, 8)).sum(axis=0) + 2) % 2).ravel()

_CORNER_OFFSETS = np.array([0.15, 0.85])  # inset fractions, used on both axes


def _class_score(cells: np.ndarray, parity: np.ndarray) -> np.ndarray:
    """Split per-cell values into a checkerboard's two colour classes and
    score by the between-class gap over the within-class spread. Plain
    mean/std on purpose: a misaligned window gets many wrong cells and must
    be punished for all of them, and robust statistics let a window with
    only a slim majority of clean cells score as highly as true alignment.
    """
    light = cells[:, :, parity == 0]
    dark = cells[:, :, parity == 1]
    gap = np.abs(light.mean(axis=-1) - dark.mean(axis=-1))
    noise = light.std(axis=-1) + dark.std(axis=-1) + 1.0
    return gap / noise


def _score_middle_ranks(gray: np.ndarray, tops: np.ndarray, lefts: np.ndarray, size: int) -> np.ndarray:
    """Coarse score: centre-sample only rows 2-5 of the candidate grid.

    Those rows are ranks 3-6 -- empty in the starting position, which is
    when this runs. Centre samples stay inside the right square up to half
    a cell of misalignment, so a coarse search grid can step in quarter-cell
    strides and still be guaranteed a well-scoring candidate near the true
    board.
    """
    n_t, n_l = len(tops), len(lefts)
    if size < _MIN_BOARD or n_t == 0 or n_l == 0:
        return np.full((n_t, n_l), -1.0)
    centers = ((np.arange(8) + 0.5) * (size / 8)).astype(int)
    ys = tops[:, None] + centers[None, 2:6]  # (n_t, 4 rows)
    xs = lefts[:, None] + centers[None, :]  # (n_l, 8 cols)
    cells = gray[ys[:, None, :, None], xs[None, :, None, :]].reshape(n_t, n_l, 32)
    return _class_score(cells, _PARITY_MID)


def _score_all_squares(gray: np.ndarray, tops: np.ndarray, lefts: np.ndarray, size: int) -> np.ndarray:
    """Precise score: all 64 cells, each sampled near its four corners.

    Corner-inset points dodge piece art (which clusters in the middle of a
    square), and the per-cell median of the four shrugs off the odd corner
    a piece or coordinate label does reach. The price is alignment
    sensitivity -- the inset is only 15% of a cell -- which is why this only
    runs in refinement, where candidates are already close.
    """
    n_t, n_l = len(tops), len(lefts)
    if size < _MIN_BOARD or n_t == 0 or n_l == 0:
        return np.full((n_t, n_l), -1.0)
    offsets = ((np.arange(8)[:, None] + _CORNER_OFFSETS[None, :]) * (size / 8)).astype(int)  # (8, 2)
    ys = tops[:, None, None] + offsets[None]  # (n_t, 8 rows, 2 corners)
    xs = lefts[:, None, None] + offsets[None]  # (n_l, 8 cols, 2 corners)
    samples = gray[ys[:, None, :, None, :, None], xs[None, :, None, :, None, :]]
    cells = np.median(samples.reshape(n_t, n_l, 8, 8, 4), axis=-1).reshape(n_t, n_l, 64)
    return _class_score(cells, _PARITY)


def _checkerboard_score(gray: np.ndarray, left: int, top: int, size: int) -> float:
    """Single-candidate convenience wrapper around _score_all_squares."""
    h, w = gray.shape
    if top < 0 or left < 0 or top + size > h or left + size > w:
        return -1.0
    return float(_score_all_squares(gray, np.array([top]), np.array([left]), size)[0, 0])


def _refine(gray: np.ndarray, left: int, top: int, size: int, pos_window: int, size_window: int) -> tuple[int, int, int]:
    """Exhaustive step-1 search in a window around a candidate box.

    The corner score saturates: every box whose 256 samples land in the
    right squares scores identically, and that tie set brackets the true
    box from both sides (slightly undersized, oversized, and shifted boxes
    can all stay clean thanks to the sampling inset). Preferring any single
    argmax therefore lands on an arbitrary edge of the tie set; the
    *centroid* of the tied boxes is the estimate the score actually
    supports. On real screenshots, where noise breaks exact ties, the band
    is narrow and this degrades gracefully toward plain argmax.
    """
    h, w = gray.shape
    grids = []
    best_score = -np.inf
    for s in range(max(_MIN_BOARD, size - size_window), min(min(h, w), size + size_window) + 1):
        tops = np.arange(max(0, top - pos_window), min(h - s, top + pos_window) + 1)
        lefts = np.arange(max(0, left - pos_window), min(w - s, left + pos_window) + 1)
        scores = _score_all_squares(gray, tops, lefts, s)
        if scores.size == 0:
            continue
        grids.append((scores, tops, lefts, s))
        best_score = max(best_score, float(scores.max()))
    if not grids:
        return left, top, size
    band = max(1e-9, 1e-3 * abs(best_score))
    tied = []
    for scores, tops, lefts, s in grids:
        for i, j in zip(*np.nonzero(scores >= best_score - band)):
            tied.append((float(lefts[j]), float(tops[i]), float(s)))
    l, t, s = np.mean(tied, axis=0)
    return int(round(l)), int(round(t)), int(round(s))


def locate_board(rgb: np.ndarray, min_size: int = 120, score_threshold: float = 3.0) -> BoardRegion | None:
    """Search `rgb` for the best-scoring 8x8 checkerboard region.

    A coarse pass runs on a downsampled copy so the exhaustive search stays
    cheap regardless of screen resolution, then the hit is refined -- first
    at the downsampled scale, then at full resolution. Each refinement
    window covers the previous stage's quantisation error (a quarter-cell
    coarse stride, then the downsampling factor); a fixed window would
    simply not contain the true board for larger strides.
    """
    gray = _to_gray(rgb)
    h, w = gray.shape

    factor = max(1, min(h, w) // 240)
    small = gray[::factor, ::factor]
    sh, sw = small.shape
    small_min = max(_MIN_BOARD, min_size // factor)
    if small_min > min(sh, sw):
        return None

    # The middle-ranks score *saturates*: once every sample lands cleanly it
    # equals the raw light/dark gap, so an argmax over it is meaningless --
    # windows 10-15% too small, shifted windows whose sample rows thread
    # between piece sprites, and (on sparse boards) whole-cell aliases all
    # tie at the exact maximum. What it is reliable for is *including* the
    # true board in its near-maximum plateau. So: gather the plateau for
    # every size, then let the all-squares corner score -- which only
    # saturates within a couple of pixels of true alignment -- pick the true
    # geometry out of it.
    found = False
    best = (-np.inf, 0, 0, 0)  # (corner score, left, top, size), small coords
    size_step = max(small_min // 6, 4)
    for size in range(small_min, min(sh, sw) + 1, size_step):
        pos_step = max(size // 32, 2)  # quarter-cell strides
        tops = np.arange(0, sh - size + 1, pos_step)
        lefts = np.arange(0, sw - size + 1, pos_step)
        scores = _score_middle_ranks(small, tops, lefts, size)
        if scores.size == 0:
            continue
        peak = float(scores.max())
        if peak < score_threshold:
            continue
        found = True
        ii, jj = np.nonzero(scores >= peak - max(0.02 * peak, 1e-6))
        if len(ii) > 64:  # pathological plateaus (e.g. checkered wallpaper)
            keep = np.linspace(0, len(ii) - 1, 64).astype(int)
            ii, jj = ii[keep], jj[keep]
        for i, j in zip(ii, jj):
            corner = _checkerboard_score(small, int(lefts[j]), int(tops[i]), size)
            if corner > best[0]:
                best = (corner, int(lefts[j]), int(tops[i]), size)

    if not found:
        return None
    _, left, top, size = best

    left, top, size = _refine(small, left, top, size, pos_window=max(size // 16, 4), size_window=size_step + 2)
    left, top, size = left * factor, top * factor, size * factor
    if factor > 1:
        # Windows sized to cover the small-scale result's remaining slack
        # (integer rounding there is worth up to ~2 full-resolution pixels
        # per unit of downsampling factor).
        left, top, size = _refine(gray, left, top, size, pos_window=2 * factor, size_window=4 * factor)
    return BoardRegion(left=left, top=top, size=size)

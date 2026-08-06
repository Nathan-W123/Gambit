"""Locate a chessboard's pixel region on screen.

Works by geometry, not colour or theme: every chess UI renders an 8x8 grid
whose squares alternate in brightness, regardless of piece set or board
skin, so detection generalises across sites automatically. What does *not*
generalise this way is knowing which squares hold which pieces -- that needs
a calibration pass (see templates.py).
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


def _checkerboard_score(gray: np.ndarray, left: int, top: int, size: int) -> float:
    """How strongly an 8x8 grid at this box alternates in brightness.

    Samples the centre of each of the 64 cells, splits into the two colour
    classes a checkerboard always has, and scores by the gap between their
    mean brightness relative to how noisy each class is internally. A real
    board scores high; random image content does not.
    """
    s = size / 8
    if s < 3:
        return -1.0
    h, w = gray.shape
    light, dark = [], []
    for row in range(8):
        cy = int(top + (row + 0.5) * s)
        if cy < 0 or cy >= h:
            return -1.0
        for col in range(8):
            cx = int(left + (col + 0.5) * s)
            if cx < 0 or cx >= w:
                return -1.0
            (light if (row + col) % 2 == 0 else dark).append(gray[cy, cx])
    light_arr = np.array(light, dtype=np.float64)
    dark_arr = np.array(dark, dtype=np.float64)
    gap = abs(light_arr.mean() - dark_arr.mean())
    noise = light_arr.std() + dark_arr.std() + 1.0
    return gap / noise


def locate_board(rgb: np.ndarray, min_size: int = 120, score_threshold: float = 3.0) -> BoardRegion | None:
    """Search `rgb` for the best-scoring 8x8 checkerboard region.

    This is a one-off calibration step, not a per-frame operation, so it
    favours simplicity (a brightness-alternation search, no OpenCV
    dependency) over raw speed. A coarse pass runs on a downsampled copy to
    keep the exhaustive search cheap regardless of the real screen
    resolution, then a small window around the coarse hit is refined at
    full resolution.
    """
    gray = _to_gray(rgb)
    h, w = gray.shape

    factor = max(1, min(h, w) // 240)
    small = gray[::factor, ::factor]
    sh, sw = small.shape
    small_min = max(8, min_size // factor)
    if small_min > min(sh, sw):
        return None

    best = None  # (score, left, top, size) in small-image coordinates
    size_step = max(small_min // 6, 4)
    for size in range(small_min, min(sh, sw) + 1, size_step):
        pos_step = max(size // 8, 2)
        for top in range(0, sh - size + 1, pos_step):
            for left in range(0, sw - size + 1, pos_step):
                score = _checkerboard_score(small, left, top, size)
                if best is None or score > best[0]:
                    best = (score, left, top, size)

    if best is None or best[0] < score_threshold:
        return None

    _, cl, ct, cs = best
    cl, ct, cs = cl * factor, ct * factor, cs * factor
    window = max(factor * 2, 16)
    best_full = None
    for size in range(max(min_size, cs - window), cs + window + 1, 4):
        for top in range(max(0, ct - window), min(h - size, ct + window) + 1, 4):
            for left in range(max(0, cl - window), min(w - size, cl + window) + 1, 4):
                score = _checkerboard_score(gray, left, top, size)
                if best_full is None or score > best_full[0]:
                    best_full = (score, left, top, size)

    if best_full is None or best_full[0] < score_threshold:
        return BoardRegion(left=cl, top=ct, size=cs)
    _, left, top, size = best_full
    return BoardRegion(left=left, top=top, size=size)

"""Piece recognition via one-shot calibration against the starting position.

No hardcoded piece art: chess always starts from the same arrangement, so
the first time a board is seen this crops a template for each of the 12
piece types (plus light/dark empty squares) straight off the screen. That
makes recognition work on any board skin or theme without shipping or
training on site-specific image assets -- the price is that calibration has
to happen while the board is in the starting position.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess
import numpy as np

from .board import BoardRegion

TEMPLATE_SIZE = 24  # small + fixed, so distance comparisons are cheap
EMPTY_LIGHT = ".L"
EMPTY_DARK = ".D"
_EMPTY_SYMBOLS = (EMPTY_LIGHT, EMPTY_DARK)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbour resize -- no PIL/scipy dependency for one small array."""
    h, w = img.shape
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float64)
    rows = (np.arange(size) * h / size).astype(int).clip(0, h - 1)
    cols = (np.arange(size) * w / size).astype(int).clip(0, w - 1)
    return img[rows][:, cols]


def _crop_square(gray: np.ndarray, region: BoardRegion, file: int, rank: int) -> np.ndarray:
    x0, y0, x1, y1 = region.square_bbox(file, rank)
    return _resize(gray[y0:y1, x0:x1], TEMPLATE_SIZE)


def _center(img: np.ndarray) -> np.ndarray:
    """Remove per-crop average brightness, so matching survives calibration
    happening under slightly different contrast/lighting than later reads.

    Deliberately *not* scaled to unit norm on top of that: an empty square
    centers to (near) zero, and that zero vector needs to stay closest to
    the empty templates rather than becoming equidistant from everything,
    which norm-based (cosine) matching would cause.
    """
    return img - img.mean()


@dataclass
class PieceTemplates:
    templates: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def capture_from_startpos(cls, rgb: np.ndarray, region: BoardRegion) -> "PieceTemplates":
        """Build templates from a screenshot of the board in its starting position."""
        gray = to_gray(rgb)
        board = chess.Board()
        buckets: dict[str, list[np.ndarray]] = {}
        for square in chess.SQUARES:
            file, rank = chess.square_file(square), chess.square_rank(square)
            piece = board.piece_at(square)
            if piece is not None:
                symbol = piece.symbol()
            else:
                symbol = EMPTY_LIGHT if (file + rank) % 2 else EMPTY_DARK
            crop = _center(_crop_square(gray, region, file, rank))
            buckets.setdefault(symbol, []).append(crop)
        return cls({sym: np.mean(crops, axis=0) for sym, crops in buckets.items()})

    def classify(self, gray: np.ndarray, region: BoardRegion, file: int, rank: int) -> str | None:
        """Return the piece symbol ('P', 'n', ...) at this square, or None if empty."""
        if not self.templates:
            raise RuntimeError("no templates captured yet -- call capture_from_startpos first")
        crop = _center(_crop_square(gray, region, file, rank))
        best_symbol, best_dist = None, float("inf")
        for symbol, template in self.templates.items():
            dist = float(np.sum((crop - template) ** 2))
            if dist < best_dist:
                best_symbol, best_dist = symbol, dist
        return None if best_symbol in _EMPTY_SYMBOLS else best_symbol

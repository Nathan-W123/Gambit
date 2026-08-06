"""Piece recognition via one-shot calibration against the starting position.

No hardcoded piece art: chess always starts from the same arrangement, so
the first time a board is seen this learns every piece type straight off
the screen. That makes recognition work on any board skin or theme without
shipping or training on site-specific image assets -- the price is that
calibration has to happen while the board is in the starting position.

What is stored per piece is a *glyph signature*: the piece's crop minus the
empty appearance of its square colour. Subtracting the background before
comparing matters more than it looks. Raw templates averaged over pieces
standing on light and dark squares get a muddy in-between background, and
the resulting background mismatch against any real crop rivals the piece
signal itself -- margins so thin that a site tinting a square (last-move
highlight) flipped a pawn into reading as empty. With backgrounds
subtracted on both sides, distances are dominated by actual glyph pixels,
uniform tints wash out as a centred residual, and signatures collected on
light and dark squares can be safely averaged together (the king and queen
only appear once per colour at calibration, so their signature comes from
a single square colour and still matches on the other).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess
import numpy as np

from .board import BoardRegion

TEMPLATE_SIZE = 32  # enough detail to keep rook and queen glyphs apart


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


def _parity(file: int, rank: int) -> int:
    return (file + rank) % 2


@dataclass
class PieceTemplates:
    signatures: dict[str, np.ndarray] = field(default_factory=dict)  # symbol -> centred glyph
    empties: dict[int, np.ndarray] = field(default_factory=dict)  # square parity -> raw background

    @classmethod
    def capture_from_startpos(cls, rgb: np.ndarray, region: BoardRegion) -> "PieceTemplates":
        """Build templates from a screenshot of the board in its starting position."""
        gray = to_gray(rgb)
        board = chess.Board()

        empty_acc: dict[int, list[np.ndarray]] = {0: [], 1: []}
        for square in chess.SQUARES:
            if board.piece_at(square) is None:
                file, rank = chess.square_file(square), chess.square_rank(square)
                empty_acc[_parity(file, rank)].append(_crop_square(gray, region, file, rank))
        empties = {parity: np.mean(crops, axis=0) for parity, crops in empty_acc.items()}

        buckets: dict[str, list[np.ndarray]] = {}
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is None:
                continue
            file, rank = chess.square_file(square), chess.square_rank(square)
            glyph = _crop_square(gray, region, file, rank) - empties[_parity(file, rank)]
            buckets.setdefault(piece.symbol(), []).append(glyph - glyph.mean())
        signatures = {sym: np.mean(glyphs, axis=0) for sym, glyphs in buckets.items()}
        return cls(signatures=signatures, empties=empties)

    def classify(self, gray: np.ndarray, region: BoardRegion, file: int, rank: int) -> str | None:
        """Return the piece symbol ('P', 'n', ...) at this square, or None if empty."""
        if not self.signatures or not self.empties:
            raise RuntimeError("no templates captured yet -- call capture_from_startpos first")
        glyph = _crop_square(gray, region, file, rank) - self.empties[_parity(file, rank)]
        glyph = glyph - glyph.mean()
        # An empty square's glyph is ~zero, so "empty" is simply the zero
        # signature competing on the same distance metric as the pieces.
        best_symbol, best_dist = None, float(np.sum(glyph**2))
        for symbol, signature in self.signatures.items():
            dist = float(np.sum((glyph - signature) ** 2))
            if dist < best_dist:
                best_symbol, best_dist = symbol, dist
        return best_symbol

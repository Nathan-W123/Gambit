"""Board-location tests, pure geometry, no real screen needed."""

from __future__ import annotations

import chess
import numpy as np

from chessml.vision.board import BoardRegion, locate_board


def _checkerboard(size: int, cell: int, light: int = 220, dark: int = 60) -> np.ndarray:
    n = size // cell
    parity = np.indices((n, n)).sum(axis=0) % 2
    cells = np.where(parity == 0, dark, light).astype(np.uint8)
    return np.kron(cells, np.ones((cell, cell), dtype=np.uint8))


def _to_rgb(gray: np.ndarray) -> np.ndarray:
    return np.stack([gray, gray, gray], axis=-1)


def _startpos_board(cell: int, light: int = 220, dark: int = 60) -> np.ndarray:
    """Checkerboard with round piece 'sprites' at the starting position --
    the state locate_board actually runs against, and the one that broke
    centre-of-square sampling (half the squares have a piece dead-centre).
    """
    img = _checkerboard(size=cell * 8, cell=cell).astype(np.float64)
    yy, xx = np.mgrid[0:cell, 0:cell]
    disc = (yy - cell / 2) ** 2 + (xx - cell / 2) ** 2 < (0.35 * cell) ** 2
    for square in chess.SQUARES:
        piece = chess.Board().piece_at(square)
        if piece is None:
            continue
        row, col = 7 - chess.square_rank(square), chess.square_file(square)
        tile = img[row * cell : (row + 1) * cell, col * cell : (col + 1) * cell]
        tile[disc] = 245 if piece.color else 25
    return img.astype(np.uint8)


def test_locates_board_embedded_in_a_larger_screenshot():
    board_img = _checkerboard(size=320, cell=40)
    canvas = np.full((600, 900), 128, dtype=np.uint8)
    top, left = 120, 250
    canvas[top : top + 320, left : left + 320] = board_img

    region = locate_board(_to_rgb(canvas))

    assert region is not None
    assert abs(region.left - left) <= 12
    assert abs(region.top - top) <= 12
    assert abs(region.size - 320) <= 24


def test_locates_board_with_pieces_at_the_starting_position():
    """Regression: piece sprites sit dead-centre on 32 of 64 squares at
    calibration time and must not drown out the checkerboard signal."""
    board_img = _startpos_board(cell=40)
    canvas = np.full((600, 900), 128, dtype=np.uint8)
    top, left = 140, 300
    canvas[top : top + 320, left : left + 320] = board_img

    region = locate_board(_to_rgb(canvas))

    assert region is not None
    assert abs(region.left - left) <= 6
    assert abs(region.top - top) <= 6
    assert abs(region.size - 320) <= 12


def test_returns_none_when_no_board_present():
    canvas = np.full((400, 400), 128, dtype=np.uint8)
    assert locate_board(_to_rgb(canvas)) is None


def test_square_bbox_and_center_orientation():
    region = BoardRegion(left=100, top=50, size=320)

    x0, y0, x1, y1 = region.square_bbox(0, 0)  # a1 -- bottom-left when unflipped
    assert (x0, y0) == (100, 50 + 7 * 40)
    assert (x1, y1) == (140, 50 + 8 * 40)

    cx, cy = region.square_center(0, 7)  # a8 -- top-left when unflipped
    assert (cx, cy) == (100 + 20, 50 + 20)

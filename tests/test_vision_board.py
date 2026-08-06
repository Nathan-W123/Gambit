"""Board-location tests, pure geometry, no real screen needed."""

from __future__ import annotations

import numpy as np

from chessml.vision.board import BoardRegion, locate_board


def _checkerboard(size: int, cell: int, light: int = 220, dark: int = 60) -> np.ndarray:
    n = size // cell
    parity = np.indices((n, n)).sum(axis=0) % 2
    cells = np.where(parity == 0, dark, light).astype(np.uint8)
    return np.kron(cells, np.ones((cell, cell), dtype=np.uint8))


def _to_rgb(gray: np.ndarray) -> np.ndarray:
    return np.stack([gray, gray, gray], axis=-1)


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

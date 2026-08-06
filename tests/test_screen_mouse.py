"""MouseController gesture tests against a recorded fake pyautogui.

pyautogui is imported lazily inside each gesture method, so planting a
stub in sys.modules is enough -- no real mouse moves during tests.
"""

from __future__ import annotations

import sys
import types

import chess
import pytest

from chessml.bot.screen import MouseController
from chessml.vision.board import BoardRegion


class FakeMouse:
    def __init__(self):
        self.events: list[tuple] = []

    def moveTo(self, x, y, duration=0.0):
        self.events.append(("move", x, y))

    def mouseDown(self):
        self.events.append(("down",))

    def mouseUp(self):
        self.events.append(("up",))

    def position(self):
        return (0, 0)

    def size(self):
        return (1920, 1080)


@pytest.fixture()
def fake(monkeypatch) -> FakeMouse:
    stub = FakeMouse()
    module = types.SimpleNamespace(
        moveTo=stub.moveTo, mouseDown=stub.mouseDown, mouseUp=stub.mouseUp,
        position=stub.position, size=stub.size,
    )
    monkeypatch.setitem(sys.modules, "pyautogui", module)
    monkeypatch.setattr("time.sleep", lambda s: None)  # don't slow the suite
    return stub


REGION = BoardRegion(left=0, top=0, size=800)  # 100px squares
E2 = (400 + 50, 600 + 50)  # e2 -> file 4, rank 1 -> unflipped col 4, row 6
E4 = (400 + 50, 400 + 50)
PARK = (800 + 60, 400)  # off the board's right edge, mid-height


def controller(region: BoardRegion = REGION) -> MouseController:
    return MouseController(region, settle_s=0)  # no idle wait in tests


def test_click_gesture_is_two_press_releases(fake):
    controller().play(chess.Move.from_uci("e2e4"), gesture="click")

    assert fake.events == [
        ("move", *E2), ("down",), ("up",),
        ("move", *E4), ("down",), ("up",),
        ("move", *PARK),
    ]


def test_drag_gesture_holds_the_button_across_the_move(fake):
    controller().play(chess.Move.from_uci("e2e4"), gesture="drag")

    mid = ((E2[0] + E4[0]) // 2, (E2[1] + E4[1]) // 2)
    assert fake.events == [
        ("move", *E2), ("down",), ("move", *mid), ("move", *E4), ("up",),
        ("move", *PARK),
    ]


def test_queen_promotion_adds_a_confirming_click(fake):
    board = chess.Board("8/P7/8/8/8/8/8/k1K5 w - - 0 1")
    move = board.parse_san("a8=Q")

    controller().play(move, gesture="click")

    a7 = REGION.square_center(0, 6)
    a8 = REGION.square_center(0, 7)
    assert fake.events == [
        ("move", *a7), ("down",), ("up",),
        ("move", *a8), ("down",), ("up",),
        ("move", *a8), ("down",), ("up",),  # promotion picker: queen first
        ("move", *PARK),
    ]


def test_flipped_region_mirrors_coordinates(fake):
    flipped = BoardRegion(left=0, top=0, size=800, flipped=True)
    controller(flipped).play(chess.Move.from_uci("e2e4"), gesture="click")

    # e2 seen from Black's side: col 7-4=3, row rank 1 -> 1
    assert fake.events[0] == ("move", 300 + 50, 100 + 50)

"""Screen-based play: read any on-screen chessboard and click moves onto it.

Unlike bot/lichess.py, which streams game state and posts moves through an
API (see the README for why that's preferred whenever it's available), this
drives a board purely through pixels and mouse clicks -- for boards that
don't expose an API: a local GUI, a non-Lichess site, or an OTB position
mirrored on screen. See chessml/vision/ for how board location and piece
recognition work; this module is just the play loop and the mouse.

    python -m chessml.bot.screen checkpoints/latest.pt

Start a fresh game with the board fully visible before running this --
calibration needs to see the starting position once. Which side the bot
plays is read off the board itself (the bottom army is the bot's; darker
bottom army means Black), and if the opponent moved before calibration
finished, that head-start move is detected and caught up automatically.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import chess

from ..base import NetEngine, load_engine
from ..perf import disable_power_throttling
from ..search import SearchEngine
from ..vision.board import BoardRegion, locate_board
from ..vision.capture import ScreenCapture
from ..vision.reader import ScreenBoardReader, board_placement, match_moves
from ..vision.templates import (
    PieceTemplates,
    detect_flipped,
    refine_to_startpos,
    startpos_alignment,
    to_gray,
)

# Below this, the grid does not line up with a starting position: pieces
# are bleeding into the ranks that ought to be bare. A correctly aligned
# board scores far above it, so this only rejects genuinely bad grids.
MIN_ALIGNMENT = 3.0


class MouseController:
    """Executes a chess move as either two clicks or a drag.

    Both gestures exist because board UIs disagree: click-to-move is the
    common fallback, but sites let users set the move method to drag-only,
    in which case two clicks land and do exactly nothing. The runner tries
    one, watches the board, and falls back to the other.
    """

    def __init__(self, region: BoardRegion, click_delay_s: float = 0.04, settle_s: float = 0.1):
        self.region = region
        self.click_delay_s = click_delay_s
        self.settle_s = settle_s
        self._parked_at: tuple | None = None

    def _wait_for_idle_cursor(self, timeout_s: float = 3.0) -> None:
        """Block until the physical mouse has been still for settle_s.

        The human opponent shares this mouse: right after they drop their
        piece their hand is still on it, and starting an injected drag at
        that moment mixes their movements into ours and corrupts the
        gesture. First move works, every reply breaks -- so wait for the
        hand to come off.
        """
        if self.settle_s <= 0:
            return
        import pyautogui

        # Nothing has touched the mouse if it is still exactly where we
        # parked it, and waiting out a settle period in that case is pure
        # cost on every move of every game.
        here = pyautogui.position()
        if self._parked_at is not None and tuple(here) == self._parked_at:
            return

        deadline = time.monotonic() + timeout_s
        last = here
        still_since = time.monotonic()
        while time.monotonic() < deadline:
            time.sleep(0.03)
            pos = pyautogui.position()
            if pos != last:
                last = pos
                still_since = time.monotonic()
            elif time.monotonic() - still_since >= self.settle_s:
                return

    def _park(self) -> None:
        """Move the cursor off the board after a gesture, so it neither
        triggers hover effects over pieces nor sits where the opponent
        wants to grab.
        """
        import pyautogui

        screen_w, screen_h = pyautogui.size()
        x = self.region.left + self.region.size + 60
        if x >= screen_w:
            x = max(0, self.region.left - 60)
        y = min(self.region.top + self.region.size // 2, screen_h - 1)
        pyautogui.moveTo(x, y)
        self._parked_at = tuple(pyautogui.position())

    def _click(self, x: int, y: int) -> None:
        """Explicit press-hold-release rather than pyautogui.click(): an
        instantaneous down/up pair is debounced as noise by some apps and
        browsers, and a ~30ms hold matches a real human click.
        """
        import pyautogui

        pyautogui.moveTo(x, y)
        pyautogui.mouseDown()
        time.sleep(0.03)
        pyautogui.mouseUp()

    def _drag(self, fx: int, fy: int, tx: int, ty: int) -> None:
        """Teleporting drags rather than glided ones -- this is bullet, the
        clock is running. The midpoint hop exists because drag recognition
        wants at least one mousemove between press and release.
        """
        import pyautogui

        pyautogui.moveTo(fx, fy)
        pyautogui.mouseDown()
        time.sleep(0.04)  # let the UI register the grab before movement
        pyautogui.moveTo((fx + tx) // 2, (fy + ty) // 2)
        pyautogui.moveTo(tx, ty)
        time.sleep(0.02)
        pyautogui.mouseUp()

    def play(self, move: chess.Move, gesture: str = "click") -> None:
        import pyautogui

        # pyautogui sleeps 0.1s after *every* call by default -- across
        # move/down/up/park that is ~half a second of clock per move.
        pyautogui.PAUSE = 0
        self._wait_for_idle_cursor()
        fx, fy = self.region.square_center(chess.square_file(move.from_square), chess.square_rank(move.from_square))
        tx, ty = self.region.square_center(chess.square_file(move.to_square), chess.square_rank(move.to_square))
        if gesture == "drag":
            self._drag(fx, fy, tx, ty)
        else:
            self._click(fx, fy)
            time.sleep(self.click_delay_s)
            self._click(tx, ty)
        if move.promotion:
            time.sleep(self.click_delay_s)
            self._pick_promotion(move.promotion, tx, ty)
        self._park()

    def _pick_promotion(self, piece_type: chess.PieceType, dest_x: int, dest_y: int) -> None:
        """Best-effort only: a promotion picker is a site-specific popup that
        isn't part of the calibrated board grid, so this can't see it. Only
        queen promotion is automated (click the destination square again,
        which is where a queen-first picker is conventionally anchored) --
        under-promotion needs a manual click.
        """
        if piece_type != chess.QUEEN:
            print(
                f"under-promotion to {chess.piece_name(piece_type)} needs a manual click "
                "-- the popup layout isn't known generically",
                file=sys.stderr,
            )
            return
        self._click(dest_x, dest_y)


@dataclasses.dataclass
class Calibration:
    """Everything learned from one look at a board: where it is, which way
    round it faces, and what its pieces look like."""

    region: BoardRegion
    templates: PieceTemplates
    capture: ScreenCapture

    @property
    def our_colour(self) -> chess.Color:
        """The bottom army is the viewer's, so a flipped board means Black."""
        return chess.BLACK if self.region.flipped else chess.WHITE

    def reader(self) -> ScreenBoardReader:
        return ScreenBoardReader(region=self.region, templates=self.templates, capture=self.capture)


def calibrate(capture: ScreenCapture | None = None, verbose: bool = True, templates_path: Path | None = None) -> Calibration | None:
    """Locate, orient, and learn the board in one screenshot. None if no
    board is on screen.

    Kept free of torch so it stays usable (and testable) without loading a
    model -- --continuous re-runs it between games, where the cost that
    matters is the half-second here, not the model.
    """
    capture = capture or ScreenCapture()
    shot = capture.grab()  # one screenshot for locate + orient + templates
    region = locate_board(shot)
    if region is None:
        return None
    # Board location scores a checkerboard, which tolerates a grid a few
    # percent too large; recognition does not. Snap onto the true grid
    # using the start position's known empty middle ranks before anything
    # reads a square -- a stretched grid put rooks on rank 3 and fooled the
    # orientation check along with it.
    gray = to_gray(shot)
    region = refine_to_startpos(gray, region)
    alignment = startpos_alignment(gray, region)
    if alignment < MIN_ALIGNMENT:
        if verbose:
            print(
                f"found an 8x8 grid at ({region.left}, {region.top}) {region.size}px, but it does "
                f"not line up with a board in the starting position (score {alignment:.1f} < "
                f"{MIN_ALIGNMENT}). Is the game already under way, or the board partly covered?",
                file=sys.stderr,
            )
        return None

    region = dataclasses.replace(region, flipped=detect_flipped(shot, region))
    if verbose:
        print(f"found board at ({region.left}, {region.top}), {region.size}px "
              f"(alignment {alignment:.1f}); bottom army is "
              f"{'black' if region.flipped else 'white'}")

    templates = None
    if templates_path is not None and Path(templates_path).exists():
        # Saved templates carry what a single look at the start position
        # cannot: pieces on both square colours, and what the edge squares
        # look like bare. They are theme-specific though, so they are only
        # trusted if they actually read the board now on screen.
        try:
            saved = PieceTemplates.load(templates_path)
            local = dataclasses.replace(region, left=0, top=0)
            crop = shot[region.top : region.top + region.size, region.left : region.left + region.size]
            wrong = saved.agrees_with(to_gray(crop), local, board_placement(chess.Board()))
            if wrong <= 2:
                if verbose:
                    print(f"reusing learned templates from {templates_path}")
                templates = saved
            elif verbose:
                print(f"ignoring {templates_path}: it misreads {wrong} squares of a fresh board",
                      file=sys.stderr)
        except Exception as exc:
            print(f"couldn't load {templates_path}: {exc!r}", file=sys.stderr)

    if templates is None:
        templates = PieceTemplates.capture_from_startpos(shot, region)
    return Calibration(region=region, templates=templates, capture=capture)


class ScreenBotRunner:
    def __init__(
        self,
        engine: NetEngine,
        our_colour: chess.Color | None = None,
        temperature: float = 0.0,
        gesture: str = "click",
        continuous: bool = False,
        templates_path: Path | None = None,
    ):
        self.engine = engine
        self.forced_colour = our_colour  # None = read it off the board orientation
        self.temperature = temperature
        self.gesture = gesture
        self.continuous = continuous
        self.templates_path = templates_path

    def _catch_up(self, board: chess.Board, reader: ScreenBoardReader, our_colour: chess.Color) -> None:
        """If the opponent moved while we were calibrating, adopt that move.

        Loading in as Black can lose the race with a fast opponent: by the
        time templates exist, White's first move is already on the board.
        The screen is then one legal ply from the start position -- find it
        and push it, and it is simply our turn.

        A couple of misread squares must not abort the game before it
        starts. Recognition is imperfect by nature here (see
        vision/templates.py), every other consumer of it tolerates that,
        and refusing to start is a far worse failure than beginning with a
        square known to be misread -- the reader recovers as soon as the
        piece moves or the highlight clears.
        """
        start = board_placement(board)
        worst: list[str] = []
        for attempt in range(3):  # a lone read can catch a mid-drag frame
            raw = reader.raw_board()
            diffs = [sq for sq in chess.SQUARES if raw[sq] != start[sq]]
            if not diffs:
                return
            if len(diffs) <= 2:
                print(
                    "starting anyway despite misread square(s): "
                    + ", ".join(
                        f"{chess.square_name(sq)}:{start[sq] or '.'}->{raw[sq] or '.'}" for sq in diffs
                    ),
                    file=sys.stderr,
                )
                return
            moves = match_moves(board, raw, max_plies=1)
            if moves and board.turn != our_colour:
                print(f"joined late -- opponent had already played {board.san(moves[0])}")
                board.push(moves[0])
                return
            worst = [
                f"{chess.square_name(sq)}:{start[sq] or '.'}->{raw[sq] or '.'}" for sq in diffs
            ]
            if attempt < 2:
                time.sleep(0.3)
        raise RuntimeError(
            "the board is not at the starting position (and not one opponent move past "
            f"it). {len(worst)} square(s) differ from a fresh board: {', '.join(worst[:12])}"
            f"{', ...' if len(worst) > 12 else ''}. Start a fresh game and rerun; if the "
            "board really is fresh, these are recognition errors worth reporting."
        )

    def run(self, calibration: Calibration | None = None) -> None:
        """Play one game, or games until interrupted with --continuous.

        Each game calibrates afresh, which is what lets the board move,
        resize, or change sides between games without a restart.
        """
        while True:
            calib = calibration or calibrate(templates_path=self.templates_path)
            calibration = None
            if calib is None:
                raise RuntimeError(
                    "couldn't find an 8x8 board on screen -- make sure it's fully visible, "
                    "not obscured, and try again"
                )
            try:
                self._play_game(calib)
            except KeyboardInterrupt:
                # Interrupted mid-game: what it learned up to here is still
                # good, unlike what a failed calibration would have taught.
                self._save_templates(calib)
                raise
            self._save_templates(calib)
            if not self.continuous:
                return
            calibration = self._await_new_game(calib.capture)

    def _save_templates(self, calib: Calibration) -> None:
        """Persist what this game taught, including on ctrl-c -- a game
        interrupted halfway has still learned most of what it saw."""
        if self.templates_path is None:
            return
        try:
            calib.templates.save(self.templates_path)
            print(f"saved learned templates to {self.templates_path}")
        except Exception as exc:
            print(f"couldn't save templates: {exc!r}", file=sys.stderr)

    def _await_new_game(self, capture: ScreenCapture) -> Calibration:
        """Block until a board is showing a fresh starting position.

        Recalibrating from scratch each game (rather than reusing the old
        region) costs about half a second and handles the board moving,
        resizing, or changing sides between games.
        """
        print("waiting for a new game (ctrl-c to stop)...")
        start = board_placement(chess.Board())
        while True:
            calib = calibrate(capture, verbose=False)
            if calib is not None:
                raw = calib.reader().raw_board()
                if sum(1 for sq in chess.SQUARES if raw[sq] != start[sq]) <= 2:
                    print(f"new game: board at ({calib.region.left}, {calib.region.top}), "
                          f"{calib.region.size}px; playing as "
                          f"{'black' if calib.our_colour == chess.BLACK else 'white'}")
                    return calib
            time.sleep(0.5)

    @staticmethod
    def _learn(reader: ScreenBoardReader, board: chess.Board, last: chess.Move) -> None:
        """Teach the templates from the position now on screen.

        The squares of the move just played are excluded: sites light them
        up, and averaging a highlight into a piece's template teaches the
        highlight rather than the piece.
        """
        try:
            reader.learn_from(board, skip={last.from_square, last.to_square})
        except Exception as exc:  # refinement is an optimisation, never fatal
            print(f"template refinement skipped: {exc!r}", file=sys.stderr)

    def _play_game(self, calib: Calibration) -> None:
        reader = calib.reader()
        mouse = MouseController(calib.region)
        board = chess.Board()

        our_colour = calib.our_colour if self.forced_colour is None else self.forced_colour
        if self.forced_colour is not None and self.forced_colour != calib.our_colour:
            print(
                f"warning: board orientation suggests "
                f"{'black' if calib.our_colour == chess.BLACK else 'white'}, but --colour overrides it",
                file=sys.stderr,
            )
        print(f"playing as {'white' if our_colour == chess.WHITE else 'black'} (ctrl-c to stop)")
        self._catch_up(board, reader, our_colour)

        while not board.is_game_over(claim_draw=True):
            if board.turn == our_colour:
                started = time.perf_counter()
                choice = self.engine.choose(board, temperature=self.temperature)
                thought_ms = (time.perf_counter() - started) * 1000
                mouse.play(choice.move, self.gesture)
                try:
                    # max_plies=2: a fast opponent can reply within one
                    # polling interval, in which case the first stable frame
                    # is already two plies ahead of `board`. prefer breaks
                    # misread-destination ties toward the move we just made.
                    confirmed = reader.wait_for_moves(board, timeout_s=5, max_plies=2, prefer=choice.move, max_mismatches=2)
                except TimeoutError:
                    # The gesture landed but the board never changed --
                    # usually the site's move-method setting only accepts
                    # the other gesture. Retry once the other way, and if
                    # that works make it the default for the rest of the
                    # game.
                    other = "drag" if self.gesture == "click" else "click"
                    print(f"move didn't register via {self.gesture} -- retrying via {other}", file=sys.stderr)
                    mouse.play(choice.move, other)
                    try:
                        confirmed = reader.wait_for_moves(board, timeout_s=5, max_plies=2, prefer=choice.move, max_mismatches=2)
                    except TimeoutError:
                        raise TimeoutError(
                            "the move registered via neither click nor drag. Either the "
                            "square coordinates are off, or synthetic input is not reaching "
                            "the app at all -- run `python tools/click_probe.py` to tell "
                            "which (see README, 'When moves don't register')."
                        ) from None
                    self.gesture = other
                # Timings, because "why is it losing on time" is answered by
                # the split between thinking and everything else.
                elapsed_ms = (time.perf_counter() - started) * 1000
                print(
                    f"ply {len(board.move_stack)}: {board.san(choice.move)} "
                    f"(p={choice.confidence:.2f}, think {thought_ms:.0f}ms, "
                    f"total {elapsed_ms:.0f}ms)"
                )
                if confirmed[0] != choice.move:
                    print(
                        f"warning: screen shows {board.san(confirmed[0])}, not the requested move -- "
                        "playing what actually landed",
                        file=sys.stderr,
                    )
                for move in confirmed:
                    if move != confirmed[0]:
                        print(f"opponent played {board.san(move)}")
                    board.push(move)
                self._learn(reader, board, confirmed[-1])
            else:
                print("waiting for opponent...")
                moves = reader.wait_for_moves(board)
                for move in moves:
                    print(f"opponent played {board.san(move)}")
                    board.push(move)
                self._learn(reader, board, moves[-1])

        print(f"game over: {board.result()} ({board.outcome().termination.name.lower()})")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--colour", choices=["auto", "white", "black"], default="auto",
                   help="auto reads the bot's side off the board orientation")
    p.add_argument("--gesture", choices=["click", "drag"], default="click",
                   help="how to enter moves; mismatches auto-fall-back to the other")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    # On by default — see the identical default flip in bot/lichess.py for
    # why. `--no-search` is the real opt-out; `--search` stays as a no-op.
    p.add_argument("--search", action="store_true",
                   help="look ahead with alpha-beta (default; kept for backward compatibility)")
    p.add_argument("--no-search", dest="search", action="store_false",
                   help="play the raw policy move with no lookahead")
    p.set_defaults(search=True)
    p.add_argument("--think-ms", type=float, default=250.0,
                   help="search time budget per move (with --search). Reading the board and "
                        "moving the mouse cost ~250ms on top of this, so budget accordingly")
    p.add_argument("--continuous", action="store_true",
                   help="keep playing new games instead of exiting after one")
    p.add_argument("--templates", type=Path, default=Path("templates/board.npz"),
                   help="where to keep what the reader learns about this board's pieces")
    p.add_argument("--no-templates", action="store_true",
                   help="do not load or save learned templates")
    a = p.parse_args(argv)

    # Startup is ~3.3s with a .pt checkpoint, ~2.5s of which is `import
    # torch` itself. Running calibration on a thread to overlap with that
    # import was measured *slower* (3.8s) -- torch's import and the
    # numpy-heavy board search contend for the GIL. Pass an exported .onnx
    # instead and torch is never imported at all (see tools/export_onnx.py).
    # This bot's window is background by definition -- you are looking at
    # the board, not at it -- which is exactly what Windows throttles to
    # efficiency cores. Thinking time is the clock here, so opt out.
    disable_power_throttling()

    print("loading model...")
    engine = load_engine(a.checkpoint, device=a.device)
    if a.search:
        engine = SearchEngine(engine, default_budget_ms=a.think_ms)

    our_colour = {"auto": None, "white": chess.WHITE, "black": chess.BLACK}[a.colour]
    ScreenBotRunner(
        engine,
        our_colour,
        temperature=a.temperature,
        gesture=a.gesture,
        continuous=a.continuous,
        templates_path=None if a.no_templates else a.templates,
    ).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

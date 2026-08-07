"""Template calibration/classification, against synthetic piece glyphs.

There's no real piece art available in a test environment, so each piece
symbol gets a deterministic pseudo-random 'glyph' pattern instead of a real
icon. The point isn't recognising real chess sets here -- it's that the
calibrate-from-startpos-then-classify pipeline correctly discriminates
between arbitrary distinct visual patterns, which is the same task real
piece art poses.
"""

from __future__ import annotations

import chess
import numpy as np
import pytest

from chessml.vision.board import BoardRegion
from chessml.vision.reader import board_placement
from chessml.vision.templates import PieceTemplates, detect_flipped, to_gray

SQUARE_PX = 40


def _glyph(symbol: str) -> tuple[np.ndarray, np.ndarray]:
    """A deterministic (fill_mask, edge_mask) pair for this symbol: most real
    piece art uses a fill colour plus a contrasting outline stroke, precisely
    so the piece stays visible on either light or dark squares -- a flat
    single-tone glyph close in value to one of the two backgrounds (as an
    earlier version of this test used) isn't representative of that and
    produced spurious failures from washed-out contrast, not a real bug.
    """
    rng = np.random.RandomState(abs(hash(symbol)) % (2**32))
    mask = rng.rand(SQUARE_PX, SQUARE_PX) > 0.5
    edge = rng.rand(SQUARE_PX, SQUARE_PX) > 0.7
    return mask & ~edge, mask & edge


def _render_square(symbol: str | None, light: bool) -> np.ndarray:
    """A piece's own colour doesn't invert with the square underneath it in
    any real chess set (a white piece stays light-coloured on both square
    colours) -- fill/edge colour here depend only on the piece's side, while
    only the background follows the square's own colour.

    The inks are deliberately chosen close to one of the two backgrounds
    (white fill near the light squares, black fill near the dark ones), the
    way real piece sets are: a piece's contrast then differs sharply by
    square colour, which is the property that made cross-colour-averaged
    signatures misread every black piece standing on a dark square.
    """
    bg = 200.0 if light else 80.0
    out = np.full((SQUARE_PX, SQUARE_PX), bg)
    if symbol is not None:
        fill, edge = _glyph(symbol)
        fill_ink, edge_ink = (215.0, 30.0) if symbol.isupper() else (65.0, 235.0)
        out[fill] = fill_ink
        out[edge] = edge_ink
    return out


def _render_board(board: chess.Board) -> np.ndarray:
    img = np.zeros((SQUARE_PX * 8, SQUARE_PX * 8, 3), dtype=np.float64)
    for square in chess.SQUARES:
        file, rank = chess.square_file(square), chess.square_rank(square)
        piece = board.piece_at(square)
        light = (file + rank) % 2 == 1
        row, col = 7 - rank, file
        patch = _render_square(piece.symbol() if piece else None, light)
        img[row * SQUARE_PX : (row + 1) * SQUARE_PX, col * SQUARE_PX : (col + 1) * SQUARE_PX, :] = patch[..., None]
    return img


@pytest.fixture(scope="module")
def region() -> BoardRegion:
    return BoardRegion(left=0, top=0, size=SQUARE_PX * 8)


@pytest.fixture(scope="module")
def templates(region) -> PieceTemplates:
    return PieceTemplates.capture_from_startpos(_render_board(chess.Board()), region)


def test_captures_all_twelve_piece_types(templates):
    assert set(templates.signatures) == set("PNBRQKpnbrqk")
    assert set(templates.empties) == {0, 1}
    for symbol in "PNBRQKpnbrqk":
        # Kings and queens get their missing square colour synthesised from
        # the empties, so every piece covers both colours.
        assert set(templates.signatures[symbol]) == {0, 1}
    # ...but the synthesised ones are flagged provisional, precisely
    # because a synthesised queen lost to a real bishop in a live game.
    assert templates.synthetic == {(s, p) for s in "QKqk" for p in (0, 1)} & templates.synthetic
    assert all(sym in "QKqk" for sym, _ in templates.synthetic)


def test_observing_replaces_a_provisional_signature_with_the_real_one():
    """The live failure this fixes: the white queen calibrates only on d1
    (light), so every dark square it visited read as a bishop. One
    observation of a queen actually standing on a dark square must replace
    the synthesised signature outright."""
    region = BoardRegion(0, 0, SQUARE_PX * 8)
    templates = PieceTemplates.capture_from_startpos(_render_board(chess.Board()), region)

    dark_for_white_queen = [p for (s, p) in templates.synthetic if s == "Q"]
    assert dark_for_white_queen, "the white queen should start with one provisional colour"
    parity = dark_for_white_queen[0]

    # d2, exactly where the live game's queen kept reading as a bishop.
    board = chess.Board("rnb1kbnr/pppp1ppp/8/8/8/8/PPPQPPPP/RNB1KBNR w KQkq - 0 1")
    assert board.piece_at(chess.D2).symbol() == "Q"
    assert _parity_of(chess.D2) == parity, "d2 must be the queen's unseen square colour"

    learned = templates.observe(to_gray(_render_board(board)), region, board_placement(board))

    assert any(item.startswith("Q on") for item in learned)
    assert ("Q", parity) not in templates.synthetic
    assert templates.classify(to_gray(_render_board(board)), region,
                              chess.square_file(chess.D2), chess.square_rank(chess.D2)) == "Q"


def test_observing_skips_requested_squares():
    """Sites light up the move just played; averaging that into a piece
    teaches the highlight rather than the piece, so those squares are
    excluded -- including from filling in a provisional signature."""
    region = BoardRegion(0, 0, SQUARE_PX * 8)
    templates = PieceTemplates.capture_from_startpos(_render_board(chess.Board()), region)
    parity = _parity_of(chess.D2)
    assert ("Q", parity) in templates.synthetic

    board = chess.Board("rnb1kbnr/pppp1ppp/8/8/8/8/PPPQPPPP/RNB1KBNR w KQkq - 0 1")
    learned = templates.observe(to_gray(_render_board(board)), region, board_placement(board),
                                skip={chess.D2})

    assert not any(item.startswith("Q on") for item in learned)
    assert ("Q", parity) in templates.synthetic, "a skipped square must teach nothing"


def _parity_of(square: int) -> int:
    return (chess.square_file(square) + chess.square_rank(square)) % 2


def test_learning_a_bare_square_fixes_a_piece_like_artifact_on_it():
    """The live failure: playing Black, d8 sat on the bottom screen row
    where sites draw file letters. Once the queen left, that label was
    exposed on a square calibration had only ever seen occupied -- and
    since "empty" is only ever measured on the middle ranks, which carry
    no labels, it read as a pawn for the rest of the game.

    The artifact here is a faint piece-shaped mark, which is the case that
    actually bites: anything resembling a glyph beats a blank hypothesis.
    """
    region = BoardRegion(0, 0, SQUARE_PX * 8)
    templates = PieceTemplates.capture_from_startpos(_render_board(chess.Board()), region)

    board = chess.Board()
    for san in ["e4", "e5", "Qh5", "Nc6"]:  # the white queen vacates d1
        board.push_san(san)

    img = _render_board(board)
    row, col = 7 - 0, 3  # d1
    tile = img[row * SQUARE_PX : (row + 1) * SQUARE_PX, col * SQUARE_PX : (col + 1) * SQUARE_PX, :]
    bg = tile.mean()
    fill, edge = _glyph("R")  # a decoration shaped like a rook, at low contrast
    tile[fill] = bg + 0.55 * (215.0 - bg)
    tile[edge] = bg + 0.55 * (30.0 - bg)
    gray = to_gray(img)

    assert templates.classify(gray, region, 3, 0) is not None, "fixture no longer misreads"

    templates.observe(gray, region, board_placement(board))

    assert templates.classify(gray, region, 3, 0) is None
    assert chess.D1 in templates.bare


def test_templates_round_trip_through_a_file(tmp_path):
    region = BoardRegion(0, 0, SQUARE_PX * 8)
    templates = PieceTemplates.capture_from_startpos(_render_board(chess.Board()), region)
    board = chess.Board()
    board.push_san("e4")
    templates.observe(to_gray(_render_board(board)), region, board_placement(board))

    path = tmp_path / "board.npz"
    templates.save(path)
    restored = PieceTemplates.load(path)

    assert set(restored.signatures) == set(templates.signatures)
    assert restored.synthetic == templates.synthetic
    assert set(restored.bare) == set(templates.bare)
    gray = to_gray(_render_board(board))
    assert restored.agrees_with(gray, region, board_placement(board)) == 0


def test_agrees_with_counts_disagreements():
    """The check that decides whether a saved file describes the board on
    screen or some other site's theme."""
    region = BoardRegion(0, 0, SQUARE_PX * 8)
    templates = PieceTemplates.capture_from_startpos(_render_board(chess.Board()), region)
    start = board_placement(chess.Board())
    gray = to_gray(_render_board(chess.Board()))

    assert templates.agrees_with(gray, region, start) == 0

    lying = dict(start)
    lying[chess.E4] = "Q"  # claim a piece on an empty square
    assert templates.agrees_with(gray, region, lying) == 1


def test_repeated_observation_keeps_templates_usable():
    """Averaging must not drift the templates into uselessness over a game."""
    region = BoardRegion(0, 0, SQUARE_PX * 8)
    templates = PieceTemplates.capture_from_startpos(_render_board(chess.Board()), region)

    board = chess.Board()
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7"]:
        board.push_san(san)
        templates.observe(to_gray(_render_board(board)), region, board_placement(board))

    gray = to_gray(_render_board(board))
    mismatches = [
        chess.square_name(sq)
        for sq in chess.SQUARES
        if templates.classify(gray, region, chess.square_file(sq), chess.square_rank(sq))
        != (board.piece_at(sq).symbol() if board.piece_at(sq) else None)
    ]
    assert not mismatches, mismatches


def test_king_on_opposite_coloured_square_classifies(templates, region):
    """Regression: the king only samples one square colour at calibration,
    and a raw cross-colour fallback carries the wrong contrast scale --
    live, a black king on dark e7 read as a knight."""
    board = chess.Board("rnbq1bnr/ppppkppp/4p3/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1")
    gray = to_gray(_render_board(board))

    assert templates.classify(gray, region, 4, 6) == "k"  # e7, dark square


def test_faint_piece_under_highlight_tint_classifies(templates, region):
    """Regression: a highlight alpha-blend compresses a glyph's contrast,
    and a plain distance then loses faint pieces to the empty hypothesis --
    live, a bishop that had just captured on a6 read as empty."""
    board = chess.Board()
    board.push_san("e4")
    img = _render_board(board)
    row, col = 7 - 3, 4  # e4
    tile = img[row * SQUARE_PX : (row + 1) * SQUARE_PX, col * SQUARE_PX : (col + 1) * SQUARE_PX, :]
    tile[:] = tile * 0.65 + 0.35 * 180.0  # alpha-blend toward a highlight colour

    assert templates.classify(to_gray(img), region, 4, 3) == "P"


def test_classifies_an_unseen_position_correctly(templates, region):
    board = chess.Board("r3k2r/pppq1ppp/2n1bn2/1B2p3/4P3/2N1BN2/PPPQ1PPP/R3K2R w KQkq - 0 1")
    gray = to_gray(_render_board(board))

    mismatches = []
    for square in chess.SQUARES:
        file, rank = chess.square_file(square), chess.square_rank(square)
        expected = board.piece_at(square)
        expected_symbol = expected.symbol() if expected else None
        got = templates.classify(gray, region, file, rank)
        if got != expected_symbol:
            mismatches.append((chess.square_name(square), expected_symbol, got))

    assert not mismatches, mismatches


def test_classify_before_calibration_raises():
    with pytest.raises(RuntimeError):
        PieceTemplates().classify(np.zeros((320, 320)), BoardRegion(0, 0, 320), 0, 0)


def test_detects_board_orientation_from_army_brightness(region):
    startpos = _render_board(chess.Board())

    assert detect_flipped(startpos, region) is False
    # A board seen from Black's side is the same image rotated 180 degrees.
    assert detect_flipped(np.rot90(startpos, 2).copy(), region) is True


def test_flipped_board_reads_back_the_whole_start_position(region):
    """Playing Black, every one of the 64 squares must map correctly --
    a systematic flip error would show up here rather than as a stray
    misread at the table."""
    from chessml.vision.reader import board_placement, read_raw_board

    flipped_img = np.rot90(_render_board(chess.Board()), 2).copy()
    flipped_region = BoardRegion(region.left, region.top, region.size, flipped=True)
    templates = PieceTemplates.capture_from_startpos(flipped_img, flipped_region)

    raw = read_raw_board(flipped_img, flipped_region, templates)

    assert raw == board_placement(chess.Board())


def test_calibrates_and_classifies_on_a_flipped_board(region):
    """Playing as Black: the screen shows the board rotated 180 degrees and
    the region carries flipped=True. Calibration and classification must
    agree on the mapping end to end."""
    flipped_img = np.rot90(_render_board(chess.Board()), 2).copy()
    flipped_region = BoardRegion(region.left, region.top, region.size, flipped=True)
    templates = PieceTemplates.capture_from_startpos(flipped_img, flipped_region)

    board = chess.Board()
    board.push_san("e4")  # white's pawn now on e4, seen from black's side
    gray = to_gray(np.rot90(_render_board(board), 2).copy())

    assert templates.classify(gray, flipped_region, 4, 3) == "P"  # e4
    assert templates.classify(gray, flipped_region, 4, 1) is None  # e2
    assert templates.classify(gray, flipped_region, 3, 7) == "q"  # d8


def test_classifies_despite_one_pixel_board_shift():
    """Regression: squares crop at different sub-pixel phases, so a
    signature sampled on one square meets slightly shifted crops on
    another. A 1px global shift of the board must not flip any square --
    live, it read a white knight on f3 as empty.

    The board is embedded in a padded canvas the way a real screenshot
    surrounds a real board: jittered crops read past the board edge, and
    against a bare image boundary they would clip and resample instead.
    """
    pad = 4

    def canvas(board: chess.Board) -> np.ndarray:
        img = _render_board(board)
        out = np.full((img.shape[0] + 2 * pad, img.shape[1] + 2 * pad, 3), 128.0)
        out[pad:-pad, pad:-pad, :] = img
        return out

    region = BoardRegion(left=pad, top=pad, size=SQUARE_PX * 8)
    templates = PieceTemplates.capture_from_startpos(canvas(chess.Board()), region)

    board = chess.Board("r3k2r/pppq1ppp/2n1bn2/1B2p3/4P3/2N1BN2/PPPQ1PPP/R3K2R w KQkq - 0 1")
    gray = to_gray(np.roll(canvas(board), (1, 1), axis=(0, 1)))

    mismatches = []
    for square in chess.SQUARES:
        file, rank = chess.square_file(square), chess.square_rank(square)
        expected = board.piece_at(square)
        expected_symbol = expected.symbol() if expected else None
        got = templates.classify(gray, region, file, rank)
        if got != expected_symbol:
            mismatches.append((chess.square_name(square), expected_symbol, got))

    assert not mismatches, mismatches


def test_highlighted_squares_still_classify(templates, region):
    """Regression: sites tint the last move's squares. A brightness shift on
    a square must not flip its piece into reading as empty (as happened to
    a pawn on a highlighted square) -- background subtraction plus
    centring should shrug a uniform tint off.
    """
    board = chess.Board()
    board.push_san("e4")
    img = _render_board(board)

    for square in [chess.E2, chess.E4]:  # the tinted from/to squares
        file, rank = chess.square_file(square), chess.square_rank(square)
        row, col = 7 - rank, file
        img[row * SQUARE_PX : (row + 1) * SQUARE_PX, col * SQUARE_PX : (col + 1) * SQUARE_PX, :] += 35

    gray = to_gray(img)
    assert templates.classify(gray, region, 4, 1) is None  # e2 now empty
    assert templates.classify(gray, region, 4, 3) == "P"  # e4 has the pawn

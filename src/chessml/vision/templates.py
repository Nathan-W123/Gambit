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
highlight) flipped a pawn into reading as empty.

Signatures are also kept *per square colour* rather than averaged across
the two, because a piece's contrast -- and therefore its signature's
magnitude -- depends heavily on what it stands on (black pieces on dark
squares are the faintest combination). An averaged signature matches
neither colour's crops well, and worse, a piece type whose only sample
happens to be low-contrast becomes a scale-matched attractor for *every*
faint crop: on a real board, all black pieces on dark squares read as the
black queen, whose lone calibration sample sits on dark d8. The king and
queen, with one sample each, still fall back to their other-colour
signature when needed -- an accepted residual risk, but no longer one that
distorts every other piece.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import chess
import numpy as np

from .board import BoardRegion

TEMPLATE_SIZE = 32  # enough detail to keep rook and queen glyphs apart


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114


_RESIZE_INDICES: dict = {}


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbour resize -- no PIL/scipy dependency for one small
    array. Index arrays are cached by shape: a board read does hundreds of
    these and they are nearly all the same handful of shapes."""
    h, w = img.shape
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float64)
    key = (h, w, size)
    indices = _RESIZE_INDICES.get(key)
    if indices is None:
        rows = (np.arange(size) * h / size).astype(int).clip(0, h - 1)
        cols = (np.arange(size) * w / size).astype(int).clip(0, w - 1)
        indices = (rows[:, None], cols[None, :])
        _RESIZE_INDICES[key] = indices
    return img[indices]


def _crop_square(gray: np.ndarray, region: BoardRegion, file: int, rank: int, dx: int = 0, dy: int = 0) -> np.ndarray:
    x0, y0, x1, y1 = region.square_bbox(file, rank)
    y0, x0 = max(0, y0 + dy), max(0, x0 + dx)
    return _resize(gray[y0 : y1 + dy, x0 : x1 + dx], TEMPLATE_SIZE)


def _parity(file: int, rank: int) -> int:
    return (file + rank) % 2


def _projection_distance(glyph: np.ndarray, signature: np.ndarray) -> float:
    """Distance after fitting an optimal gain to the signature.

    Highlight tints alpha-blend the whole square toward a colour, which
    compresses a glyph's contrast without changing its shape -- a plain
    distance then loses faint pieces to the empty hypothesis (a freshly
    landed bishop on a tinted square read as empty). Fitting a bounded
    scalar gain makes matching contrast-tolerant while the clamp keeps a
    shape mismatch from being explained away by extreme scaling.
    """
    denom = float(np.sum(signature**2)) + 1e-9
    gain = min(1.5, max(0.5, float(np.sum(glyph * signature)) / denom))
    return float(np.sum((glyph - gain * signature) ** 2))


class _Integral:
    """Summed-area tables, so any cell's standard deviation is O(1).

    Refinement scores thousands of candidate grids, each needing the
    variance of all 64 cells. Slicing those out in Python costs seconds;
    from integral images the whole 8x8 grid is a handful of vectorised
    lookups.
    """

    def __init__(self, gray: np.ndarray):
        g = np.asarray(gray, dtype=np.float64)
        self.shape = g.shape
        self.total = np.zeros((g.shape[0] + 1, g.shape[1] + 1))
        self.total_sq = np.zeros_like(self.total)
        self.total[1:, 1:] = g.cumsum(0).cumsum(1)
        self.total_sq[1:, 1:] = (g * g).cumsum(0).cumsum(1)

    def cell_stds(self, region: BoardRegion) -> np.ndarray | None:
        """Standard deviation of every cell, shape (8, 8) by screen row and
        column -- alignment scoring predates knowing the orientation."""
        h, w = self.shape
        if region.left < 0 or region.top < 0 or region.left + region.size > w or region.top + region.size > h:
            return None
        s = region.size / 8
        ys = (region.top + np.arange(9) * s).astype(int)
        xs = (region.left + np.arange(9) * s).astype(int)
        y0, y1 = ys[:-1][:, None], ys[1:][:, None]
        x0, x1 = xs[:-1][None, :], xs[1:][None, :]
        area = (y1 - y0) * (x1 - x0)
        if np.any(area <= 0):
            return None

        def rect(table: np.ndarray) -> np.ndarray:
            return table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]

        mean = rect(self.total) / area
        mean_sq = rect(self.total_sq) / area
        return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))


def _alignment(integral: _Integral, region: BoardRegion) -> float:
    stds = integral.cell_stds(region)
    if stds is None:
        return -1.0
    return float(stds[[0, 1, 6, 7]].mean()) / (float(stds[2:6].mean()) + 1.0)


def startpos_alignment(gray: np.ndarray, region: BoardRegion) -> float:
    """How well this grid lines up with a board in the starting position.

    Uses the one thing known for certain at calibration time: the middle
    four ranks are bare and the outer two on each side are full. A correct
    grid therefore has near-uniform middle cells and busy outer ones. A
    grid that is offset or the wrong size bleeds pieces into the middle
    cells, which shows up immediately as variance where there should be
    none. Independent of piece appearance, board theme, and orientation.
    """
    return _alignment(_Integral(gray), region)


def refine_to_startpos(gray: np.ndarray, region: BoardRegion, window: int = 24, size_window: int = 48) -> BoardRegion:
    """Nudge a located region onto the board's true grid.

    Board location scores a checkerboard, which stays high while the grid
    is a few percent too large -- the samples still land on the right
    squares. Recognition is far less forgiving: a 3% oversize is ~2.5px of
    drift per square, twenty by the far edge, which is enough to slide a
    back-rank piece into the cell above it. Live, that produced a start
    position read with rooks and knights on rank 3.

    The window has to cover what location can get wrong -- tens of pixels
    in both position and size -- which is a quarter of a million candidate
    grids at step 1. Two things make it affordable: integral images, so
    each candidate's 64 cell variances are a handful of vectorised lookups
    rather than 64 array slices, and a coarse pass at step 4 before the
    step-1 pass, which cuts the count by ~300x. Both are needed; either
    alone still takes seconds.
    """
    integral = _Integral(gray)

    def sweep(around: BoardRegion, span: int, size_span: int, step: int) -> BoardRegion:
        best = (_alignment(integral, around), around)
        for size in range(around.size - size_span, around.size + size_span + 1, step):
            for top in range(around.top - span, around.top + span + 1, step):
                for left in range(around.left - span, around.left + span + 1, step):
                    candidate = BoardRegion(left=left, top=top, size=size, flipped=around.flipped)
                    score = _alignment(integral, candidate)
                    if score > best[0]:
                        best = (score, candidate)
        return best[1]

    coarse = sweep(region, window, size_window, step=4)
    return sweep(coarse, 4, 4, step=1)


def detect_flipped(rgb: np.ndarray, region: BoardRegion) -> bool:
    """True if the board is shown from Black's point of view.

    At the starting position the bottom two rows of the screen region hold
    the viewer's own army, and in essentially every piece set the white
    army is brighter than the black one. Compare the signed brightness of
    the two armies' glyphs (piece crop minus same-coloured empty square,
    sampled from the always-empty middle rows) and the darker bottom army
    means the viewer -- and therefore this bot -- is playing Black.
    """
    gray = to_gray(rgb)
    base = BoardRegion(region.left, region.top, region.size, flipped=False)

    empty_acc: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for row in range(2, 6):  # middle rows: empty at the start position
        for col in range(8):
            file, rank = col, 7 - row
            empty_acc[_parity(file, rank)].append(_crop_square(gray, base, file, rank))
    empties = {parity: np.mean(crops, axis=0) for parity, crops in empty_acc.items()}

    def army_brightness(rows: list[int]) -> float:
        values = []
        for row in rows:
            for col in range(8):
                file, rank = col, 7 - row
                crop = _crop_square(gray, base, file, rank)
                values.append(float((crop - empties[_parity(file, rank)]).mean()))
        return float(np.mean(values))

    return army_brightness([6, 7]) < army_brightness([0, 1])


MAX_SAMPLES = 16  # cap so templates keep adapting instead of freezing

# Alignment offsets tried per square. Squares land on fractional pixel
# boundaries (a board's size is rarely a multiple of 8), so a signature
# sampled on one square meets crops on another shifted by up to a pixel --
# enough to lose the faintest piece/square combinations. The diagonals
# earn their ~80% extra cost: dropping to a cross broke recovery from a
# board shifted a pixel in both axes at once, which is precisely what
# fractional square boundaries produce.
_OFFSETS = tuple((dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1))


@dataclass
class PieceTemplates:
    # symbol -> square parity -> centred glyph. Parity 0 is a dark square
    # (a1), parity 1 light (h1).
    signatures: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)
    empties: dict[int, np.ndarray] = field(default_factory=dict)  # square parity -> raw background
    # (symbol, parity) pairs the start position never showed, currently
    # filled by synthesis and replaced outright by the first real sighting.
    synthetic: set = field(default_factory=set)
    counts: dict = field(default_factory=dict)  # (symbol, parity) -> samples averaged in
    # What each specific square looks like bare, learned as squares empty
    # out during play. Squares are not interchangeable: sites draw file and
    # rank coordinates into the edge squares, and calibration can only
    # measure "empty" on the middle ranks (the only empty squares at the
    # start position), which have no coordinates on them. Live, a queen
    # leaving d8 exposed a coordinate letter and the square read as a pawn
    # for the rest of the game.
    bare: dict = field(default_factory=dict)  # square -> centred bare crop
    # parity -> (symbols, stacked signatures, their squared norms). Every
    # poll classifies 64 squares, so the per-call numpy overhead of
    # comparing signatures one at a time dominated the whole move loop.
    _stacks: dict = field(default_factory=dict, repr=False, compare=False)

    def _stacked(self, parity: int):
        cached = self._stacks.get(parity)
        if cached is not None:
            return cached
        symbols = sorted(self.signatures)
        rows = []
        for symbol in symbols:
            by_parity = self.signatures[symbol]
            signature = by_parity.get(parity)
            if signature is None:  # pre-synthesis templates; defensive
                signature = next(iter(by_parity.values()))
            rows.append(signature.ravel())
        stack = np.stack(rows)
        self._stacks[parity] = (symbols, stack, (stack * stack).sum(axis=1))
        return self._stacks[parity]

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

        buckets: dict[tuple[str, int], list[np.ndarray]] = {}
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is None:
                continue
            file, rank = chess.square_file(square), chess.square_rank(square)
            parity = _parity(file, rank)
            glyph = _crop_square(gray, region, file, rank) - empties[parity]
            buckets.setdefault((piece.symbol(), parity), []).append(glyph - glyph.mean())
        signatures: dict[str, dict[int, np.ndarray]] = {}
        counts: dict = {}
        for (symbol, parity), glyphs in buckets.items():
            signatures.setdefault(symbol, {})[parity] = np.mean(glyphs, axis=0)
            counts[(symbol, parity)] = len(glyphs)

        # Kings and queens appear on one square colour only, and a raw
        # cross-colour fallback carries the wrong contrast scale -- live, a
        # king on a dark square lost to the knight's correctly-faint dark
        # signature. Synthesis gets closer: an opaque piece's crop is
        # background-independent over its own pixels and equals the
        # background elsewhere, so
        #   glyph_on_q = glyph_on_p + (empty_p - empty_q)
        # holds pixel-for-pixel away from antialiased edges. Closer is not
        # good enough on its own, though -- live, a synthesised white queen
        # lost to the bishop's *real* sample on every dark square it
        # visited. So these are marked provisional and `observe` replaces
        # them with the real thing the first time one is actually seen.
        synthetic = set()
        for symbol, by_parity in signatures.items():
            for parity in (0, 1):
                if parity not in by_parity:
                    other = 1 - parity
                    synth = by_parity[other] + (empties[other] - empties[parity])
                    by_parity[parity] = synth - synth.mean()
                    synthetic.add((symbol, parity))
        return cls(signatures=signatures, empties=empties, synthetic=synthetic, counts=counts)

    def save(self, path) -> None:
        """Persist everything learned, so a later session starts knowing
        this board's piece set and its coordinate-labelled edge squares
        rather than relearning them mid-game."""
        blob = {"__size__": np.array([TEMPLATE_SIZE])}
        for symbol, by_parity in self.signatures.items():
            for parity, signature in by_parity.items():
                blob[f"sig|{symbol}|{parity}"] = signature
        for parity, empty in self.empties.items():
            blob[f"empty|{parity}"] = empty
        for square, crop in self.bare.items():
            blob[f"bare|{square}"] = crop
        blob["__synthetic__"] = np.array([f"{s}|{p}" for s, p in sorted(self.synthetic)], dtype=object)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **blob)

    @classmethod
    def load(cls, path) -> "PieceTemplates":
        with np.load(path, allow_pickle=True) as blob:
            if int(blob["__size__"][0]) != TEMPLATE_SIZE:
                raise ValueError("template file was written at a different resolution")
            signatures: dict[str, dict[int, np.ndarray]] = {}
            empties, bare = {}, {}
            for key in blob.files:
                parts = key.split("|")
                if parts[0] == "sig":
                    signatures.setdefault(parts[1], {})[int(parts[2])] = blob[key]
                elif parts[0] == "empty":
                    empties[int(parts[1])] = blob[key]
                elif parts[0] == "bare":
                    bare[int(parts[1])] = blob[key]
            synthetic = {
                (item.split("|")[0], int(item.split("|")[1]))
                for item in blob["__synthetic__"].tolist()
            }
        return cls(signatures=signatures, empties=empties, synthetic=synthetic, bare=bare)

    def agrees_with(self, gray: np.ndarray, region: BoardRegion, placement: dict) -> int:
        """How many squares this template set reads differently from
        `placement` -- the check that decides whether a loaded file
        actually describes the board now on screen."""
        wrong = 0
        for square, symbol in placement.items():
            got = self.classify(gray, region, chess.square_file(square), chess.square_rank(square))
            wrong += got != symbol
        return wrong

    def observe(self, gray: np.ndarray, region: BoardRegion, placement: dict, skip: set | None = None) -> list[str]:
        """Learn from a position already known to be correct.

        The bot tracks the true game state, so after every confirmed move
        it knows exactly what stands on all 64 squares -- which is a
        supply of perfectly labelled training data that calibration's one
        look at the starting position cannot match. This is what finally
        fixes pieces the start position shows on only one square colour:
        the first time the white queen genuinely stands on a dark square,
        its provisional synthesised signature is replaced by the real one.

        `skip` should hold the squares of the move just played, whose
        last-move highlight would otherwise be averaged into the piece
        itself. Returns a description of any provisional signature made
        real, for logging.
        """
        skip = skip or set()
        learned = []
        for square, symbol in placement.items():
            if square in skip:
                continue
            file, rank = chess.square_file(square), chess.square_rank(square)
            if symbol is None:
                # What this exact square looks like with nothing on it,
                # coordinate labels and all.
                crop = _crop_square(gray, region, file, rank)
                seen = self.bare.get(square)
                key = ("", square)
                if seen is None:
                    self.bare[square] = crop - crop.mean()
                    self.counts[key] = 1
                else:
                    n = min(self.counts.get(key, 1), MAX_SAMPLES)
                    self.bare[square] = (seen * n + (crop - crop.mean())) / (n + 1)
                    self.counts[key] = n + 1
                continue
            parity = _parity(file, rank)
            glyph = _crop_square(gray, region, file, rank) - self.empties[parity]
            glyph = glyph - glyph.mean()

            key = (symbol, parity)
            if key in self.synthetic:
                self.signatures[symbol][parity] = glyph
                self.synthetic.discard(key)
                self.counts[key] = 1
                learned.append(f"{symbol} on {'light' if parity else 'dark'}")
            else:
                n = min(self.counts.get(key, 1), MAX_SAMPLES)
                self.signatures[symbol][parity] = (self.signatures[symbol][parity] * n + glyph) / (n + 1)
                self.counts[key] = n + 1
        self._stacks.clear()  # signatures moved; the stacked copies are stale
        return learned

    def classify(self, gray: np.ndarray, region: BoardRegion, file: int, rank: int) -> str | None:
        """Return the piece symbol ('P', 'n', ...) at this square, or None if empty.

        Crops are compared at nine +-1px alignment offsets and the best-
        aligned distance wins. Squares crop at different sub-pixel phases
        (board size is rarely a multiple of 8), so a signature sampled on
        one square meets crops on another square slightly shifted -- and a
        1px shift costs roughly the glyph's edge energy, which for the
        faintest piece/square combinations (white on light, black on dark)
        is enough to lose to the empty hypothesis. Piece types with a
        single calibration sample per square colour (N, B, R) have no
        multi-sample averaging to blur the phase away, so they are the ones
        that flipped in practice: a white knight on f3 read as empty.
        """
        if not self.signatures or not self.empties:
            raise RuntimeError("no templates captured yet -- call capture_from_startpos first")
        parity = _parity(file, rank)
        crops = np.stack([
            _crop_square(gray, region, file, rank, dx, dy).ravel() for dx, dy in _OFFSETS
        ])
        glyphs = crops - self.empties[parity].ravel()[None, :]
        glyphs -= glyphs.mean(axis=1, keepdims=True)

        # All nine alignments against all twelve signatures in one matmul.
        # Written out rather than looping because this runs 64 times per
        # poll: ||g - a*s||^2 expanded, with `a` the bounded gain from
        # _projection_distance.
        symbols, stack, norms = self._stacked(parity)
        dots = glyphs @ stack.T
        gains = np.clip(dots / (norms[None, :] + 1e-9), 0.5, 1.5)
        distances = (glyphs * glyphs).sum(axis=1)[:, None] - 2 * gains * dots + gains * gains * norms[None, :]
        offset, index = np.unravel_index(int(distances.argmin()), distances.shape)
        best_symbol, best_dist = symbols[index], float(distances[offset, index])

        # The empty hypothesis is measured against what this exact square
        # looks like bare, once that has been seen. Until then it falls
        # back to "the glyph is ~zero", which is right only for squares
        # carrying no coordinate label.
        bare = self.bare.get(chess.square(file, rank))
        if bare is not None:
            centred = crops - crops.mean(axis=1, keepdims=True)
            residual = centred - bare.ravel()[None, :]
            empty_best = float((residual * residual).sum(axis=1).min())
        else:
            empty_best = float((glyphs * glyphs).sum(axis=1).min())
        return None if empty_best <= best_dist else best_symbol

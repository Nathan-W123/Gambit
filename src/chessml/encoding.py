"""Board and move encoding for the policy/value network.

Positions are always encoded from the perspective of the side to move: when
Black is to move the board is mirrored (ranks flipped, colours swapped) so the
network only ever sees a "White to move" position. This halves what the network
has to learn, at the cost of having to mirror moves back on the way out.

Input planes (17 binary + 1 scalar = 18 channels of 8x8):
    0-5    our pieces, in order P N B R Q K
    6-11   their pieces, same order
    12-15  castling rights: our K, our Q, their K, their Q
    16     en passant target square
    17     halfmove clock, broadcast as clock/100 (built at tensor time)

Move encoding is the AlphaZero scheme: 73 move types x 64 from-squares = 4672.
    planes 0-55   "queen" moves: 8 directions x 7 distances
    planes 56-63  knight moves
    planes 64-72  underpromotions: 3 directions x 3 pieces (N, B, R)
Queen promotions are encoded as ordinary queen moves, not as underpromotions.

The index is `plane * 64 + from_square`, deliberately plane-major: that is
exactly the memory layout of a (73, 8, 8) conv output flattened, so the policy
head can emit logits straight from a 1x1 conv with no dense layer in between.
"""

from __future__ import annotations

import struct

import chess
import numpy as np

N_BINARY_PLANES = 17
INPUT_PLANES = 18
POLICY_SIZE = 64 * 73

_PIECE_ORDER = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

# (delta_file, delta_rank), in the canonical AlphaZero order N NE E SE S SW W NW.
_QUEEN_DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]

_KNIGHT_DIRS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]

# Underpromotion capture direction (delta_file) and the piece promoted to.
_UNDERPROMO_FILES = [-1, 0, 1]
_UNDERPROMO_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]


def _queen_plane(df: int, dr: int) -> int | None:
    """Plane index for a sliding move of (df, dr), or None if not a ray move."""
    for dist in range(1, 8):
        for d_idx, (ux, uy) in enumerate(_QUEEN_DIRS):
            if (ux * dist, uy * dist) == (df, dr):
                return d_idx * 7 + (dist - 1)
    return None


def _plane_to_delta(plane: int) -> tuple[int, int]:
    """Inverse of _queen_plane / knight plane lookup."""
    if plane < 56:
        d_idx, dist = divmod(plane, 7)
        ux, uy = _QUEEN_DIRS[d_idx]
        return ux * (dist + 1), uy * (dist + 1)
    return _KNIGHT_DIRS[plane - 56]


def canonical_board(board: chess.Board) -> chess.Board:
    """Return `board` oriented so that the side to move is White."""
    return board if board.turn == chess.WHITE else board.mirror()


def canonical_move(move: chess.Move, turn: chess.Color) -> chess.Move:
    """Mirror `move` into canonical orientation when Black is to move."""
    if turn == chess.WHITE:
        return move
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
    )


def uncanonical_move(move: chess.Move, turn: chess.Color) -> chess.Move:
    """Inverse of `canonical_move` (mirroring is its own inverse)."""
    return canonical_move(move, turn)


def move_to_index(move: chess.Move, turn: chess.Color = chess.WHITE) -> int:
    """Encode `move` as a policy index in [0, 4672).

    `turn` is the side to move on the *original* board; the move is mirrored
    into canonical orientation first.
    """
    move = canonical_move(move, turn)
    from_sq, to_sq = move.from_square, move.to_square
    df = chess.square_file(to_sq) - chess.square_file(from_sq)
    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)

    if move.promotion in _UNDERPROMO_PIECES:
        d_idx = _UNDERPROMO_FILES.index(df)
        p_idx = _UNDERPROMO_PIECES.index(move.promotion)
        plane = 64 + d_idx * 3 + p_idx
    elif (df, dr) in _KNIGHT_DIRS:
        plane = 56 + _KNIGHT_DIRS.index((df, dr))
    else:
        q = _queen_plane(df, dr)
        if q is None:
            raise ValueError(f"move {move.uci()} is neither a ray nor a knight move")
        plane = q

    return plane * 64 + from_sq


def index_to_move(
    index: int, turn: chess.Color = chess.WHITE, board: chess.Board | None = None
) -> chess.Move:
    """Decode a policy index back into a move on the original orientation.

    The encoding is genuinely ambiguous without the board: a ray move from the
    7th to the 8th rank is a queen promotion if a pawn is moving and an
    ordinary piece move otherwise, and the index alone cannot tell you which.
    Pass `board` to resolve it. Without a board this assumes the pawn case,
    which is wrong for e.g. a queen playing a7-b8.

    In practice the engine never hits this: it goes through
    `legal_move_indices`, which keeps the original move objects.
    """
    plane, from_sq = divmod(index, 64)

    if plane >= 64:
        d_idx, p_idx = divmod(plane - 64, 3)
        df, dr = _UNDERPROMO_FILES[d_idx], 1
        promotion = _UNDERPROMO_PIECES[p_idx]
    else:
        df, dr = _plane_to_delta(plane)
        promotion = None

    file_ = chess.square_file(from_sq) + df
    rank = chess.square_rank(from_sq) + dr
    if not (0 <= file_ < 8 and 0 <= rank < 8):
        raise ValueError(f"index {index} decodes to an off-board square")

    to_sq = chess.square(file_, rank)
    if promotion is None and plane < 56 and rank == 7 and chess.square_rank(from_sq) == 6:
        mover = canonical_board(board).piece_at(from_sq) if board is not None else None
        if board is None or (mover is not None and mover.piece_type == chess.PAWN):
            promotion = chess.QUEEN

    return uncanonical_move(chess.Move(from_sq, to_sq, promotion=promotion), turn)


def _build_index_table() -> list[list[int]]:
    """[from][to] -> policy index for every move but an underpromotion."""
    table = [[-1] * 64 for _ in range(64)]
    for from_sq in range(64):
        for to_sq in range(64):
            if from_sq == to_sq:
                continue
            try:
                table[from_sq][to_sq] = move_to_index(chess.Move(from_sq, to_sq))
            except ValueError:
                pass  # not reachable by any piece
    return table


_INDEX_TABLE = _build_index_table()


# Shared move objects, so generating a position's moves allocates none.
_QUIET = [[chess.Move(f, t) for t in range(64)] for f in range(64)]
_PROMOTIONS = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)  # python-chess's order


def _indexed(moves: list[chess.Move], turn: chess.Color) -> tuple[list[chess.Move], list[int]]:
    flip = 0 if turn == chess.WHITE else 56  # XOR 56 mirrors the rank
    return moves, [
        _INDEX_TABLE[m.from_square ^ flip][m.to_square ^ flip]
        if m.promotion is None or m.promotion == chess.QUEEN
        else move_to_index(m, turn)
        for m in moves
    ]


# (from, to, mover's colour) -> the four promotions and their indices.
_PROMOTION_TABLE = {
    (f, t, turn): _indexed([chess.Move(f, t, piece) for piece in _PROMOTIONS], turn)
    for turn, start, step in ((chess.WHITE, 48, 8), (chess.BLACK, 8, -8))
    for f in range(start, start + 8)
    for t in range(f + step - 1, f + step + 2)
    if abs(chess.square_file(f) - chess.square_file(t)) <= 1
}


def legal_moves_and_indices(board: chess.Board) -> tuple[list[chess.Move], list[int]]:
    """`board.legal_moves` and their policy indices, in python-chess's order.

    Runs once per search node. Working square sets out directly and reading
    moves and indices from tables costs a fraction of what a generator that
    builds each move does. The awkward cases (in check, en passant on offer,
    variants, odd king counts) are rare, and go to python-chess.
    """
    turn = board.turn
    ours, theirs = board.occupied_co[turn], board.occupied_co[not turn]
    occupied, all_pawns, ep = board.occupied, board.pawns, board.ep_square
    pawns, kings = all_pawns & ours, board.kings & ours
    knights = board.knights & theirs
    straight = (board.rooks | board.queens) & theirs
    diagonal = (board.bishops | board.queens) & theirs

    simple = (
        type(board) is chess.Board
        and kings
        and not kings & (kings - 1)
        and not (ep is not None and chess.BB_PAWN_ATTACKS[not turn][ep] & pawns)
    )
    pinned = 0
    if simple:
        king = kings.bit_length() - 1
        # Entry 0 of an attack table is an empty line: every slider that
        # would hit the king if nothing stood between.
        snipers = (
            (chess.BB_RANK_ATTACKS[king][0] | chess.BB_FILE_ATTACKS[king][0]) & straight
            | chess.BB_DIAG_ATTACKS[king][0] & diagonal
        )
        checked = chess.BB_KNIGHT_ATTACKS[king] & knights or (
            chess.BB_PAWN_ATTACKS[turn][king] & all_pawns & theirs
        )
        while snipers and not checked:
            sniper = snipers.bit_length() - 1
            snipers ^= 1 << sniper
            between = chess.between(king, sniper) & occupied
            if not between:
                checked = True
            elif not between & (between - 1):
                pinned |= between
        pinned &= ours
        simple = not checked
    if not simple:
        return _indexed(list(board.legal_moves), turn)

    flip = 0 if turn == chess.WHITE else 56
    moves: list[chess.Move] = []
    indices: list[int] = []

    pieces = ours & ~pawns
    while pieces:
        square = pieces.bit_length() - 1
        bit = 1 << square
        pieces ^= bit
        targets = board.attacks_mask(square) & ~ours
        if bit == kings:
            safe = 0
            while targets:
                to = targets.bit_length() - 1
                targets ^= 1 << to
                if not (
                    chess.BB_KNIGHT_ATTACKS[to] & knights
                    or chess.BB_PAWN_ATTACKS[turn][to] & all_pawns & theirs
                    or chess.BB_KING_ATTACKS[to] & board.kings & theirs
                    or chess.BB_DIAG_ATTACKS[to][0] & diagonal
                    and chess.BB_DIAG_ATTACKS[to][chess.BB_DIAG_MASKS[to] & occupied] & diagonal
                    or chess.BB_RANK_ATTACKS[to][0] & straight
                    and chess.BB_RANK_ATTACKS[to][chess.BB_RANK_MASKS[to] & occupied] & straight
                    or chess.BB_FILE_ATTACKS[to][0] & straight
                    and chess.BB_FILE_ATTACKS[to][chess.BB_FILE_MASKS[to] & occupied] & straight
                ):
                    safe |= 1 << to
            targets = safe
        elif bit & pinned:
            targets &= chess.ray(king, square)
        row, index_row = _QUIET[square], _INDEX_TABLE[square ^ flip]
        while targets:
            to = targets.bit_length() - 1
            targets ^= 1 << to
            moves.append(row[to])
            indices.append(index_row[to ^ flip])

    if board.castling_rights & ours:
        for move in board.generate_castling_moves():
            moves.append(move)
            indices.append(_INDEX_TABLE[move.from_square ^ flip][move.to_square ^ flip])

    if not pawns:
        return moves, indices

    # Captures, then single steps, then double steps.
    attacks = chess.BB_PAWN_ATTACKS[turn]
    if turn == chess.WHITE:
        capturers = pawns & (chess.shift_down_left(theirs) | chess.shift_down_right(theirs))
    else:
        capturers = pawns & (chess.shift_up_left(theirs) | chess.shift_up_right(theirs))
    steps = []
    while capturers:
        square = capturers.bit_length() - 1
        bit = 1 << square
        capturers ^= bit
        targets = attacks[square] & theirs
        if bit & pinned:
            targets &= chess.ray(king, square)
        while targets:
            to = targets.bit_length() - 1
            targets ^= 1 << to
            steps.append((square, to))

    if pinned:  # a pinned pawn can only advance along the king's own file
        pawns &= ~pinned | chess.BB_FILES[king & 7]
    if turn == chess.WHITE:
        back = -8
        single = pawns << 8 & ~occupied
        double = single << 8 & ~occupied & chess.BB_RANK_4
    else:
        back = 8
        single = pawns >> 8 & ~occupied
        double = single >> 8 & ~occupied & chess.BB_RANK_5
    while single:
        to = single.bit_length() - 1
        single ^= 1 << to
        steps.append((to + back, to))
    while double:
        to = double.bit_length() - 1
        double ^= 1 << to
        steps.append((to + 2 * back, to))

    for square, to in steps:
        if 8 <= to < 56:
            moves.append(_QUIET[square][to])
            indices.append(_INDEX_TABLE[square ^ flip][to ^ flip])
        else:
            promotions, promotion_indices = _PROMOTION_TABLE[square, to, turn]
            moves += promotions
            indices += promotion_indices
    return moves, indices


def legal_move_indices(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    """Return the legal moves and their policy indices, in matching order."""
    moves, indices = legal_moves_and_indices(board)
    return moves, np.array(indices, dtype=np.int64)


def position_key(board: chess.Board) -> tuple:
    """Everything the network and the move generator see, hashable:
    (pieces and castling and turn, en passant square, clock, chess960)."""
    white, black = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    placement = (
        board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
        white, black, board.castling_rights, board.turn,
    )  # fmt: skip
    return placement, board.ep_square, board.halfmove_clock, board.chess960


_PACK_WHITE = struct.Struct("<17Q").pack
# Reversing a bitboard's bytes flips its ranks, which is Black's mirror.
_PACK_BLACK = struct.Struct(">17Q").pack


def encode_keys(keys: list[tuple]) -> np.ndarray:
    """`encode_position` for a whole batch of `position_key`s at once,
    shape (B, 18, 8, 8)."""
    rows, clocks = [], []
    for (p, n, b, r, q, k, white, black, castling, turn), ep, clock, _ in keys:
        if turn:
            pack, us, them = _PACK_WHITE, white, black
            rights = (chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8)
        else:
            pack, us, them = _PACK_BLACK, black, white
            rights = (chess.BB_H8, chess.BB_A8, chess.BB_H1, chess.BB_A1)
        k_us, q_us, k_them, q_them = [chess.BB_ALL if castling & c else 0 for c in rights]
        rows.append(pack(
            p & us, n & us, b & us, r & us, q & us, k & us,
            p & them, n & them, b & them, r & them, q & them, k & them,
            k_us, q_us, k_them, q_them, 0 if ep is None else 1 << ep,
        ))  # fmt: skip
        clocks.append(min(clock, 100) / 100.0)
    bits = np.unpackbits(np.frombuffer(b"".join(rows), dtype=np.uint8), bitorder="little")
    out = np.empty((len(keys), INPUT_PLANES, 8, 8), dtype=np.float32)
    out[:, :N_BINARY_PLANES] = bits.reshape(-1, N_BINARY_PLANES, 8, 8)
    out[:, N_BINARY_PLANES] = np.array(clocks, dtype=np.float32)[:, None, None]
    return out


def encode_planes(board: chess.Board) -> np.ndarray:
    """Encode `board` as the 17 binary planes, shape (17, 8, 8), dtype bool.

    Built from the bitboards directly: this runs once per evaluated
    position, and mirroring a whole board for Black costs more than the rest
    of the encoding put together.
    """
    us, them = board.occupied_co[board.turn], board.occupied_co[not board.turn]
    kinds = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    masks = [k & us for k in kinds] + [k & them for k in kinds]
    # Bit n is square n, i.e. rank * 8 + file, so little-endian bytes are ranks.
    bits = np.unpackbits(np.array(masks, dtype="<u8").view(np.uint8), bitorder="little")

    planes = np.zeros((N_BINARY_PLANES, 8, 8), dtype=bool)
    white = board.turn == chess.WHITE
    pieces = bits.reshape(12, 8, 8)
    planes[:12] = pieces if white else pieces[:, ::-1]

    ours = (chess.BB_H1, chess.BB_A1)
    theirs = (chess.BB_H8, chess.BB_A8)
    for i, corner in enumerate(ours + theirs if white else theirs + ours):
        if board.castling_rights & corner:
            planes[12 + i] = True

    if board.ep_square is not None:
        square = board.ep_square if white else chess.square_mirror(board.ep_square)
        planes[16, chess.square_rank(square), chess.square_file(square)] = True

    return planes


def pack_planes(planes: np.ndarray) -> np.ndarray:
    """Bit-pack (17, 8, 8) bool planes into 136 bytes for on-disk storage."""
    return np.packbits(planes.reshape(-1))


def unpack_planes(packed: np.ndarray) -> np.ndarray:
    """Inverse of `pack_planes`."""
    bits = np.unpackbits(packed, count=N_BINARY_PLANES * 64)
    return bits.reshape(N_BINARY_PLANES, 8, 8).astype(np.float32)


def unpack_batch(packed: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """Network inputs, (B, 18, 8, 8) float32, from B packed positions."""
    n = len(packed)
    out = np.empty((n, INPUT_PLANES, 8, 8), dtype=np.float32)
    bits = np.unpackbits(packed, axis=1, count=N_BINARY_PLANES * 64)
    out[:, :N_BINARY_PLANES] = bits.reshape(n, N_BINARY_PLANES, 8, 8)
    out[:, N_BINARY_PLANES] = np.minimum(clock, 100).astype(np.float32)[:, None, None] / 100.0
    return out


def build_input(planes: np.ndarray, halfmove_clock: int) -> np.ndarray:
    """Stack the binary planes with the scalar clock plane, shape (18, 8, 8)."""
    if planes.dtype != np.float32:
        planes = planes.astype(np.float32)
    clock = np.full((1, 8, 8), min(halfmove_clock, 100) / 100.0, dtype=np.float32)
    return np.concatenate([planes, clock], axis=0)


def encode_position(board: chess.Board) -> np.ndarray:
    """Convenience: board straight to a (18, 8, 8) float32 network input."""
    return build_input(encode_planes(board).astype(np.float32), board.halfmove_clock)

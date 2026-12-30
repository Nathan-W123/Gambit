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


def legal_move_indices(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    """Return the legal moves and their policy indices, in matching order.

    Runs once per search node, hence the table rather than `move_to_index`.
    """
    moves = list(board.legal_moves)
    flip = 0 if board.turn == chess.WHITE else 56  # XOR 56 mirrors the rank
    idx = [
        _INDEX_TABLE[m.from_square ^ flip][m.to_square ^ flip]
        if m.promotion is None or m.promotion == chess.QUEEN
        else move_to_index(m, board.turn)
        for m in moves
    ]
    return moves, np.array(idx, dtype=np.int64)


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

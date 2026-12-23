"""Canonical mover-POV board packing and move indexing for neural engines.

Board representation (33 bytes, lossless for any 4-field FEN):
- `board`: 32 bytes, nibble-packed over python-chess square indices 0..63 (a1=0 .. h8=63).
  Even square `2*k` sits in the low nibble (`byte & 0x0F`), odd square `2*k+1` in the high
  nibble (`byte >> 4`). Always from the side-to-move's POV: if Black is to move, ranks are
  flipped (`sq ^ 56`) and colours swapped so the mover is always White playing up the board.
  Codes: 0 empty | 1..6 mover's P N B R Q K | 7..12 opponent's p n b r q k.
- `flags`: 1 byte:
  - bits 0..3: castling rights in mover POV (bit 0 = us_K, 1 = us_Q, 2 = them_K, 3 = them_Q)
  - bits 4..7: legal en-passant file 0..7 (in mover POV, target square is always 40 + ep_file),
    or 8 when no en-passant square is set.

Move representation (`N_MOVES = 4168`, fits in uint16; `NO_MOVE = 65535`):
- `0..4095`: `from_sq * 64 + to_sq` in mover POV. Covers every normal move and queen
  promotions (unambiguous because a rank-7 pawn moving to rank 8 must promote).
- `4096..4167`: underpromotions (knight=0, bishop=1, rook=2) from rank 7 (`from_file` 0..7)
  to rank 8 (`to_file - from_file` in {-1, 0, +1}):
      4096 + from_file * 9 + (df + 1) * 3 + promo_offset
"""

from __future__ import annotations

import chess
import numpy as np

BOARD_BYTES = 32
N_BASE_MOVES = 4096
N_UNDERPROMOS = 72
N_MOVES = N_BASE_MOVES + N_UNDERPROMOS  # 4168
NO_MOVE = 65535
NO_EP = 8

_WHITE_MAP: dict[str, int] = {
    "P": 1,
    "N": 2,
    "B": 3,
    "R": 4,
    "Q": 5,
    "K": 6,
    "p": 7,
    "n": 8,
    "b": 9,
    "r": 10,
    "q": 11,
    "k": 12,
}
_BLACK_MAP: dict[str, int] = {
    "p": 1,
    "n": 2,
    "b": 3,
    "r": 4,
    "q": 5,
    "k": 6,
    "P": 7,
    "N": 8,
    "B": 9,
    "R": 10,
    "Q": 11,
    "K": 12,
}
_PROMO_TO_OFFSET = {"n": 0, "b": 1, "r": 2}
_OFFSET_TO_PROMO = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
_PIECE_PROMO_TO_OFFSET = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}

# Precomputed (from_sq, to_sq, to_file, promo_offset) for the 72 underpromotion slots.
# Out-of-board edge pairs (a-file left, h-file right) clamp to valid indices so gather
# ops stay in-bounds; those slots are never legal moves and are masked out at inference.
UNDERPROMO_FROM = np.empty(N_UNDERPROMOS, dtype=np.int64)
UNDERPROMO_TO = np.empty(N_UNDERPROMOS, dtype=np.int64)
UNDERPROMO_TO_FILE = np.empty(N_UNDERPROMOS, dtype=np.int64)
UNDERPROMO_KIND = np.empty(N_UNDERPROMOS, dtype=np.int64)
for _ff in range(8):
    for _df_idx, _df in enumerate((-1, 0, 1)):
        _tf = min(max(_ff + _df, 0), 7)
        for _pk in range(3):
            _slot = _ff * 9 + _df_idx * 3 + _pk
            UNDERPROMO_FROM[_slot] = 48 + _ff
            UNDERPROMO_TO[_slot] = 56 + _tf
            UNDERPROMO_TO_FILE[_slot] = _tf
            UNDERPROMO_KIND[_slot] = _pk


def pack_fen(fen: str) -> tuple[bytes, int, bool]:
    """Fast pure-Python FEN -> (32-byte board, flags byte, black_to_move).

    Accepts 4-field (Eval DB) or 6-field FENs. Note: relies on the FEN's en-passant field
    as given (Eval DB already normalizes EP to legal captures, matching `board.epd()`).
    """
    parts = fen.split()
    placement, turn, castling, ep = parts[0], parts[1], parts[2], parts[3]
    black = turn == "b"
    pmap = _BLACK_MAP if black else _WHITE_MAP

    squares = bytearray(64)
    # FEN ranks run 8 down to 1 (rank index 7..0). Flipping for Black maps rank r -> 7 - r.
    rank = 0 if black else 7
    rank_step = 1 if black else -1
    sq = rank * 8
    for ch in placement:
        if ch == "/":
            rank += rank_step
            sq = rank * 8
        elif "1" <= ch <= "8":
            sq += ord(ch) - 48
        else:
            squares[sq] = pmap[ch]
            sq += 1

    packed = bytes(squares[i] | (squares[i + 1] << 4) for i in range(0, 64, 2))

    c_bits = 0
    if castling != "-":
        us_k_sq = squares[4] == 6
        them_k_sq = squares[60] == 12
        if black:
            if "k" in castling and us_k_sq and squares[7] == 4:
                c_bits |= 1
            if "q" in castling and us_k_sq and squares[0] == 4:
                c_bits |= 2
            if "K" in castling and them_k_sq and squares[63] == 10:
                c_bits |= 4
            if "Q" in castling and them_k_sq and squares[56] == 10:
                c_bits |= 8
        else:
            if "K" in castling and us_k_sq and squares[7] == 4:
                c_bits |= 1
            if "Q" in castling and us_k_sq and squares[0] == 4:
                c_bits |= 2
            if "k" in castling and them_k_sq and squares[63] == 10:
                c_bits |= 4
            if "q" in castling and them_k_sq and squares[56] == 10:
                c_bits |= 8

    ep_file = NO_EP if ep == "-" else (ord(ep[0]) - 97)
    flags = (ep_file << 4) | c_bits
    return packed, flags, black


def pack_board(board: chess.Board) -> tuple[np.ndarray, int]:
    """Encode a `python-chess` Board -> (uint8[32] packed board, uint8 flags).

    Uses `board.epd()` semantics for legal en passant so encoding matches `pack_fen` on
    Lichess Eval DB positions identically.
    """
    black = board.turn == chess.BLACK
    us, them = board.turn, not board.turn
    squares = bytearray(64)
    for pt in chess.PIECE_TYPES:
        for sq in chess.scan_forward(board.pieces_mask(pt, us)):
            squares[sq ^ 56 if black else sq] = pt
        for sq in chess.scan_forward(board.pieces_mask(pt, them)):
            squares[sq ^ 56 if black else sq] = pt + 6
    packed = np.fromiter(
        (squares[i] | (squares[i + 1] << 4) for i in range(0, 64, 2)),
        dtype=np.uint8,
        count=32,
    )

    c_bits = 0
    if board.has_kingside_castling_rights(us):
        c_bits |= 1
    if board.has_queenside_castling_rights(us):
        c_bits |= 2
    if board.has_kingside_castling_rights(them):
        c_bits |= 4
    if board.has_queenside_castling_rights(them):
        c_bits |= 8

    ep_file = chess.square_file(board.ep_square) if board.has_legal_en_passant() else NO_EP
    return packed, (ep_file << 4) | c_bits


def unpack_board(packed: np.ndarray) -> np.ndarray:
    """[... , 32] uint8 -> [..., 64] uint8 piece codes (0..12)."""
    low = packed & 0x0F
    high = packed >> 4
    out = np.empty(packed.shape[:-1] + (64,), dtype=np.uint8)
    out[..., 0::2] = low
    out[..., 1::2] = high
    return out


def encode_move_uci(uci: str, black_to_move: bool) -> int:
    """UCI move string -> canonical mover-POV move index in `0..4167`."""
    from_file = ord(uci[0]) - 97
    from_rank = ord(uci[1]) - 49
    to_file = ord(uci[2]) - 97
    to_rank = ord(uci[3]) - 49
    if black_to_move:
        from_rank = 7 - from_rank
        to_rank = 7 - to_rank
    from_sq = from_rank * 8 + from_file
    to_sq = to_rank * 8 + to_file
    if len(uci) == 5:
        promo = uci[4]
        if promo != "q":
            df = to_file - from_file
            return N_BASE_MOVES + from_file * 9 + (df + 1) * 3 + _PROMO_TO_OFFSET[promo]
    return from_sq * 64 + to_sq


def encode_move(move: chess.Move, black_to_move: bool) -> int:
    """`chess.Move` -> canonical mover-POV move index in `0..4167`."""
    from_sq = move.from_square ^ 56 if black_to_move else move.from_square
    to_sq = move.to_square ^ 56 if black_to_move else move.to_square
    if move.promotion is not None and move.promotion != chess.QUEEN:
        from_file = from_sq & 7
        to_file = to_sq & 7
        df = to_file - from_file
        return N_BASE_MOVES + from_file * 9 + (df + 1) * 3 + _PIECE_PROMO_TO_OFFSET[move.promotion]
    return from_sq * 64 + to_sq


def encode_reply_uci(uci: str, root_black_to_move: bool) -> int:
    """Opponent's reply UCI move -> `from_sq * 64 + to_sq` (`0..4095`) in root's mover POV.

    Uses the same board coordinates as the root position (ignoring underpromotion piece
    type, which is <0.05% of replies) so the auxiliary reply head reads directly off the
    root's 64 square embeddings.
    """
    from_file = ord(uci[0]) - 97
    from_rank = ord(uci[1]) - 49
    to_file = ord(uci[2]) - 97
    to_rank = ord(uci[3]) - 49
    if root_black_to_move:
        from_rank = 7 - from_rank
        to_rank = 7 - to_rank
    return (from_rank * 8 + from_file) * 64 + (to_rank * 8 + to_file)


def decode_move(idx: int, board: chess.Board) -> chess.Move:
    """Canonical mover-POV move index -> `chess.Move` on `board`."""
    black = board.turn == chess.BLACK
    if idx < N_BASE_MOVES:
        from_sq, to_sq = divmod(idx, 64)
        real_from = from_sq ^ 56 if black else from_sq
        real_to = to_sq ^ 56 if black else to_sq
        piece = board.piece_at(real_from)
        promo = None
        if piece is not None and piece.piece_type == chess.PAWN and to_sq >= 56:
            promo = chess.QUEEN
        return chess.Move(real_from, real_to, promotion=promo)
    rem = idx - N_BASE_MOVES
    from_file, rem = divmod(rem, 9)
    df_idx, promo_offset = divmod(rem, 3)
    from_sq = 48 + from_file
    to_sq = 56 + from_file + (df_idx - 1)
    real_from = from_sq ^ 56 if black else from_sq
    real_to = to_sq ^ 56 if black else to_sq
    return chess.Move(real_from, real_to, promotion=_OFFSET_TO_PROMO[promo_offset])


def legal_moves_encoded(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    """Return `(legal_moves, canonical_indices)` for `board`."""
    black = board.turn == chess.BLACK
    moves = list(board.legal_moves)
    indices = np.fromiter((encode_move(m, black) for m in moves), dtype=np.int64, count=len(moves))
    return moves, indices


def _build_mirror_move_lut() -> np.ndarray:
    """Horizontal file-mirror (`a<->h`, `sq ^ 7`) LUT over all `N_MOVES = 4168` indices."""
    lut = np.empty(N_MOVES, dtype=np.int64)
    for idx in range(N_BASE_MOVES):
        f_sq, t_sq = divmod(idx, 64)
        lut[idx] = (f_sq ^ 7) * 64 + (t_sq ^ 7)
    for ff in range(8):
        for df_idx in range(3):
            for pk in range(3):
                src = N_BASE_MOVES + ff * 9 + df_idx * 3 + pk
                dst = N_BASE_MOVES + (7 - ff) * 9 + (2 - df_idx) * 3 + pk
                lut[src] = dst
    return lut


MIRROR_MOVE_LUT: np.ndarray = _build_mirror_move_lut()


def mirror_packed_boards(boards: np.ndarray) -> np.ndarray:
    """Horizontally mirror nibble-packed `uint8[..., 32]` boards (`file -> 7 - file`)."""
    b = np.asarray(boards, dtype=np.uint8)
    orig_shape = b.shape
    swapped = ((b & 0x0F) << 4) | (b >> 4)
    return swapped.reshape(-1, 8, 4)[:, :, ::-1].reshape(orig_shape).copy()


def mirror_flags(flags: np.ndarray) -> np.ndarray:
    """Horizontally mirror `flags` byte for castling-free boards (flips legal EP file)."""
    fl = np.asarray(flags, dtype=np.uint8)
    ep = fl >> 4
    flipped = np.where(ep < 8, ((7 - ep) << 4).astype(np.uint8), fl)
    return np.where((fl & 0x0F) == 0, flipped, fl)


def mirror_move_indices(indices: np.ndarray) -> np.ndarray:
    """Horizontally mirror encoded move indices (`0..4167`), preserving `NO_MOVE`."""
    arr = np.asarray(indices)
    valid = (arr >= 0) & (arr < N_MOVES)
    safe = np.where(valid, arr, 0).astype(np.int64)
    mapped = MIRROR_MOVE_LUT[safe]
    return np.where(valid, mapped, arr).astype(arr.dtype)

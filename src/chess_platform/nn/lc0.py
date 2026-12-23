"""Lc0 network inputs and outputs, for using Leela networks (e.g. BT4) as teachers.

A port of the parts of lc0's `src/neural/encoder.cc` (GPL-3.0, like this repo) that a
network in the classical 112-plane input format needs (`INPUT_CLASSICAL_112_PLANE`, which
BT4 uses):

- 8 history boards x 13 planes, newest first: our 6 piece types, their 6, and a
  "this position occurred before" plane. Every board is seen from the side to move *now*
  (mirrored vertically when Black is to move), so "ours" is always the current mover.
- planes 104-107: we can castle queenside / kingside, they can castle queenside /
  kingside (all ones or all zeros); 108: all ones if Black is to move; 109: the rule-50
  ply counter (raw, not scaled); 110: zeros; 111: ones.
- the 1858-entry policy index of a legal move (`MoveToNNIndex`, castling written as
  king-takes-rook, a knight promotion as the plain move), and the same move's index in
  this repo's 4168-move policy (nn/moves.py).

History comes from the board's move stack (`board.root()` plus the moves played). When a
game has fewer than 8 positions, `fill` says what goes in the missing slots:
    "fen_only"  lc0's default: repeat the root position (with a last double pawn push
                undone if it left an en passant square), unless the root is the standard
                start position, in which case leave them empty;
    "none"      leave them empty (all-zero planes).
Lc0 networks are trained on self-play games, so their inputs always carry real history;
how much a position without history costs has to be measured.

Masks are uint64 (square a1 = bit 0 ... h8 = bit 63, as in lc0); `planes_to_float`
expands them to the `[B, 112, 8, 8]` float input of an exported network
(`lc0 leela2onnx`).
"""

from __future__ import annotations

import chess
import numpy as np

from .moves import encode_move

N_PLANES = 112
N_POLICY = 1858
N_HISTORY = 8
AUX = 104  # kAuxPlaneBase = 8 history boards x 13 planes
INPUT_CLASSICAL_112_PLANE = 1
FILL_MODES = ("fen_only", "none")

_M64 = (1 << 64) - 1
_PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


# ---- policy index table ----------------------------------------------------


def _queen_knight_targets(sq: int) -> list[int]:
    f0, r0 = sq % 8, sq // 8
    out = []
    for to in range(64):
        if to == sq:
            continue
        df, dr = abs(to % 8 - f0), abs(to // 8 - r0)
        if df == 0 or dr == 0 or df == dr or {df, dr} == {1, 2}:
            out.append(to)
    return out


def _build_move_strs() -> list[str]:
    """lc0's kMoveStrs: from a1..h8, every queen or knight move in to-square order; then
    the rank-7 promotions to q, r, b (a knight promotion is the plain move)."""
    names = [chess.square_name(s) for s in range(64)]
    out = [names[s] + names[t] for s in range(64) for t in _queen_knight_targets(s)]
    for f in range(8):
        for tf in (f - 1, f, f + 1):
            if 0 <= tf < 8:
                out += [f"{names[48 + f]}{names[56 + tf]}{p}" for p in "qrb"]
    return out


MOVE_STRS: list[str] = _build_move_strs()
assert len(MOVE_STRS) == N_POLICY
_STR_TO_IDX = {s: i for i, s in enumerate(MOVE_STRS)}


def _mirror(bb: int) -> int:
    """Swap ranks 1 <-> 8 (lc0 ReverseBytesInBytes)."""
    return int.from_bytes(bb.to_bytes(8, "little"), "big")


# ---- input planes ----------------------------------------------------------


def _board_planes(board: chess.Board, mover: chess.Color) -> list[int]:
    """12 piece masks of `board` from `mover`'s point of view (mover's pieces first)."""
    flip = mover == chess.BLACK
    out = []
    for color in (mover, not mover):
        for pt in _PIECES:
            bb = board.pieces_mask(pt, color)
            out.append(_mirror(bb) if flip else bb)
    return out


def _undo_double_push(planes: list[int], root: chess.Board, mover: chess.Color) -> list[int]:
    """lc0's fill trick: a root position with an en passant square came from a double pawn
    push by the side not to move at the root; put that pawn back on its start square for
    the (invented) earlier boards. `planes` are in the current mover's frame."""
    planes = list(planes)
    owner = not root.turn
    file = chess.square_file(root.ep_square)
    start = chess.square(file, 1 if owner == chess.WHITE else 6)
    land = chess.square(file, 3 if owner == chess.WHITE else 4)
    if mover == chess.BLACK:
        start ^= 56
        land ^= 56
    idx = 0 if owner == mover else 6
    planes[idx] = (planes[idx] | (1 << start)) & ~(1 << land) & _M64
    return planes


_START_BOARD = chess.Board()
_START_WHITE_PLANES = tuple(_board_planes(_START_BOARD, chess.WHITE))


def encode_planes(board: chess.Board, fill: str = "fen_only") -> tuple[np.ndarray, np.ndarray]:
    """(masks uint64[112], values float32[112]) for the current position of `board`,
    with history from its move stack (classical 112-plane format)."""
    if fill not in FILL_MODES:
        raise ValueError(f"fill must be one of {FILL_MODES}, got {fill!r}")
    mover = board.turn
    masks = [0] * N_PLANES
    values = np.ones(N_PLANES, dtype=np.float32)

    if not board.move_stack:
        # Fast path for single-position FENs / Eval DB records: zero board copies.
        planes = _board_planes(board, mover)
        for j in range(12):
            masks[j] = planes[j]
        if fill == "fen_only" and (mover == chess.BLACK or tuple(planes) != _START_WHITE_PLANES):
            hist_planes = (
                _undo_double_push(planes, board, mover) if board.ep_square is not None else planes
            )
            for i in range(1, N_HISTORY):
                base = i * 13
                for j in range(12):
                    masks[base + j] = hist_planes[j]
    else:
        # Positions newest first, with how often each occurred earlier in the game.
        b = board.copy(stack=True)
        history: list[chess.Board] = [b.copy(stack=False)]
        while b.move_stack and len(history) < N_HISTORY:
            b.pop()
            history.append(b.copy(stack=False))
        # Repetition counts need the whole game, not just the last 8 positions.
        game = board.copy(stack=True)
        seen: list = []
        while True:
            seen.append(game._transposition_key())
            if not game.move_stack:
                break
            game.pop()
        seen.reverse()  # oldest first; seen[-1] is the current position
        n_game = len(seen)

        for i, h in enumerate(history):
            pos_index = n_game - 1 - i
            planes = _board_planes(h, mover)
            for j in range(12):
                masks[i * 13 + j] = planes[j]
            if seen[pos_index] in seen[:pos_index]:
                masks[i * 13 + 12] = _M64

        if len(history) < N_HISTORY and fill == "fen_only":
            root = history[-1]
            if root.board_fen() != chess.STARTING_BOARD_FEN or root.turn != chess.WHITE:
                planes = _board_planes(root, mover)
                # lc0 keeps a FEN's en passant square whether or not a capture is legal.
                if root.ep_square is not None:
                    planes = _undo_double_push(planes, root, mover)
                for i in range(len(history), N_HISTORY):
                    for j in range(12):
                        masks[i * 13 + j] = planes[j]

    them = not mover
    if board.has_queenside_castling_rights(mover):
        masks[AUX + 0] = _M64
    if board.has_kingside_castling_rights(mover):
        masks[AUX + 1] = _M64
    if board.has_queenside_castling_rights(them):
        masks[AUX + 2] = _M64
    if board.has_kingside_castling_rights(them):
        masks[AUX + 3] = _M64
    if mover == chess.BLACK:
        masks[AUX + 4] = _M64
    masks[AUX + 5] = _M64
    values[AUX + 5] = float(board.halfmove_clock)
    masks[AUX + 7] = _M64
    return np.array(masks, dtype=np.uint64), values


def planes_to_float(masks: np.ndarray, values: np.ndarray) -> np.ndarray:
    """uint64[..., 112] masks + float32[..., 112] values -> float32[..., 112, 8, 8]."""
    bits = ((masks[..., None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).astype(np.float32)
    return (bits * values[..., None]).reshape(*masks.shape, 8, 8)


# ---- policy ----------------------------------------------------------------


def lc0_policy_index(board: chess.Board, move: chess.Move) -> int:
    """lc0's 1858 index of a legal `move` on `board` (classical format: no transform)."""
    from_sq, to_sq = move.from_square, move.to_square
    if board.is_castling(move):
        # lc0 writes castling as king-takes-rook.
        to_sq = chess.square(7 if chess.square_file(to_sq) == 6 else 0, chess.square_rank(to_sq))
    if board.turn == chess.BLACK:
        from_sq ^= 56
        to_sq ^= 56
    promo = ""
    if move.promotion is not None and move.promotion != chess.KNIGHT:
        promo = chess.piece_symbol(move.promotion)
    return _STR_TO_IDX[chess.square_name(from_sq) + chess.square_name(to_sq) + promo]


def legal_policy_indices(board: chess.Board) -> tuple[list[chess.Move], np.ndarray, np.ndarray]:
    """(legal moves, their lc0 1858 indices, their indices in this repo's 4168 policy)."""
    moves = list(board.legal_moves)
    black = board.turn == chess.BLACK
    lc0_idx = np.fromiter((lc0_policy_index(board, m) for m in moves), np.int64, len(moves))
    our_idx = np.fromiter((encode_move(m, black) for m in moves), np.int64, len(moves))
    return moves, lc0_idx, our_idx

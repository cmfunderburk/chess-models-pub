"""lc0 input/policy encoding. The full check against lc0's own bindings (7,417 positions:
random games, FEN roots with moves, puzzles with and without PGN history) was run with the
lczero.backends module; these tests pin the facts that check established."""

import chess
import numpy as np
import pytest

from chess_platform.nn.lc0 import (
    AUX,
    MOVE_STRS,
    N_POLICY,
    encode_planes,
    lc0_policy_index,
    legal_policy_indices,
    planes_to_float,
)
from chess_platform.nn.moves import encode_move

ALL = (1 << 64) - 1


def test_move_table():
    assert len(MOVE_STRS) == N_POLICY == len(set(MOVE_STRS))
    assert MOVE_STRS[:3] == ["a1b1", "a1c1", "a1d1"]
    assert MOVE_STRS[-3:] == ["h7h8q", "h7h8r", "h7h8b"]
    assert not any(s.endswith("n") for s in MOVE_STRS)


def test_start_position_planes():
    masks, values = encode_planes(chess.Board())
    assert masks[0] == 0xFF00  # our pawns
    assert masks[5] == 1 << chess.E1  # our king
    assert masks[6] == 0x00FF_0000_0000_0000  # their pawns
    assert masks[11] == 1 << chess.E8
    # The game starts at the standard position: no history to fill.
    assert not masks[13:AUX].any()
    assert list(masks[AUX : AUX + 4]) == [ALL] * 4  # all castling rights
    assert masks[AUX + 4] == 0  # White to move
    assert masks[AUX + 7] == ALL
    assert values[AUX + 5] == 0.0


def test_black_to_move_is_mirrored_with_history():
    board = chess.Board()
    board.push_san("e4")
    masks, _ = encode_planes(board)
    assert masks[0] == 0xFF00  # Black's pawns, seen from Black's side
    assert masks[6] == ((0x00FF_0000_0000_0000 & ~(1 << chess.E7)) | (1 << chess.E5))
    # The previous position (start) is also seen from Black's side.
    assert masks[13 + 0] == 0xFF00
    assert masks[13 + 6] == 0x00FF_0000_0000_0000
    assert masks[AUX + 4] == ALL


def test_fen_root_is_repeated_with_double_push_undone():
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2")
    masks, _ = encode_planes(board, fill="fen_only")
    # Earlier boards: Black's e-pawn back on e7.
    assert masks[13 + 6] & (1 << chess.E7)
    assert not masks[13 + 6] & (1 << chess.E5)
    assert masks[6] & (1 << chess.E5)  # the current board is unchanged
    for i in range(1, 8):
        assert masks[i * 13 + 6] == masks[13 + 6]
    empty, _ = encode_planes(board, fill="none")
    assert not empty[13:AUX].any()


def test_repetition_plane():
    board = chess.Board()
    for san in ("Nf3", "Nf6", "Ng1", "Ng8"):
        board.push_san(san)
    masks, _ = encode_planes(board)
    assert masks[12] == ALL  # the start position again
    assert masks[13 + 12] == 0


@pytest.mark.parametrize(
    ("fen", "uci", "lc0"),
    [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "e1h1"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", "e1a1"),
        ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8", "e1h1"),
        ("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8q", "a7a8q"),
        ("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8n", "a7a8"),
        ("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8r", "a7a8r"),
        ("k7/8/8/8/8/8/p6K/8 b - - 0 1", "a2a1b", "a7a8b"),
    ],
)
def test_policy_index(fen, uci, lc0):
    board = chess.Board(fen)
    assert lc0_policy_index(board, chess.Move.from_uci(uci)) == MOVE_STRS.index(lc0)


def test_legal_indices_align_with_repo_encoding():
    board = chess.Board("r3k2r/pPpp1ppp/8/4p3/4P3/8/PPPP1PpP/R3K2R b KQkq - 0 1")
    moves, lc0_idx, our_idx = legal_policy_indices(board)
    assert len(set(lc0_idx.tolist())) == len(moves) == len(set(our_idx.tolist()))
    for m, o in zip(moves, our_idx, strict=True):
        assert o == encode_move(m, True)


def test_planes_to_float():
    masks, values = encode_planes(chess.Board())
    x = planes_to_float(masks, values)
    assert x.shape == (112, 8, 8)
    assert x[0, 1].tolist() == [1.0] * 8  # our pawns on rank 2 (row = rank)
    assert x[AUX + 7].sum() == 64
    assert np.all(x[AUX + 4] == 0)

"""E0 baseline: one-ply material greed.

For each legal move, it makes the move and scores the result from the mover's
side:
- checkmate is +inf;
- any draw (stalemate, repetition, 50-move rule, insufficient material) is 0;
- otherwise the score is the material balance in pawns.

It plays the best-scoring move and breaks ties at random. It takes the biggest
capture on offer and never sees the recapture, so it's an anchor and a plumbing
test, not a real opponent.
"""

from __future__ import annotations

import math
import random

import chess

from ..rules import outcome
from .base import BaseEngine, Limits

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def material_balance(board: chess.Board, color: chess.Color) -> int:
    """Material of `color` minus material of the opponent, in pawns."""
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        total += value * (
            len(board.pieces(piece_type, color)) - len(board.pieces(piece_type, not color))
        )
    return total


class GreedyEngine(BaseEngine):
    def __init__(self, seed: int | None = None) -> None:
        self.name = "greedy"
        self.rng = random.Random(seed)

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move:
        mover = board.turn
        best_score = -math.inf
        best: list[chess.Move] = []
        for move in board.legal_moves:
            board.push(move)
            result = outcome(board)
            if result is None:
                score = material_balance(board, mover)
            elif result.winner == mover:
                score = math.inf
            else:
                score = 0  # a draw: the mover can't be mated by its own move
            board.pop()
            if score > best_score:
                best_score, best = score, [move]
            elif score == best_score:
                best.append(move)
        return self.rng.choice(best)

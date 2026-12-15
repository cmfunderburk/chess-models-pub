"""E0 baseline: a uniformly random legal move."""

from __future__ import annotations

import random

import chess

from .base import BaseEngine, Limits


class RandomEngine(BaseEngine):
    def __init__(self, seed: int | None = None) -> None:
        self.name = "random"
        self.rng = random.Random(seed)

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move:
        return self.rng.choice(list(board.legal_moves))

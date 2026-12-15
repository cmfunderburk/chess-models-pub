"""Adapter: any external UCI binary (Stockfish, Lc0, Fairy-Stockfish) as an Engine.

It is built on python-chess's `chess.engine`, which runs the subprocess and the
protocol. `SimpleEngine` is safe to call from a worker thread, which the UI does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chess
import chess.engine

from .base import BaseEngine, Limits

# Used when the caller sets no limit at all. A bare `go` would think forever.
FALLBACK_LIMITS = Limits(movetime=0.1)


class UciEngine(BaseEngine):
    """An external engine process.

    options: UCI options set once at startup, e.g. {"Skill Level": 3}.
    fixed_limits: if set, this replaces the caller's limits on every move.
        Use it for opponents defined by their budget, e.g. "Stockfish at depth 1".
    """

    def __init__(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        options: dict[str, Any] | None = None,
        fixed_limits: Limits | None = None,
    ) -> None:
        self.path = Path(path)
        self._engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
        if options:
            self._engine.configure(options)
        self.name = name or self._engine.id.get("name", self.path.name)
        self.fixed_limits = fixed_limits
        self._game = object()  # a new token makes python-chess send `ucinewgame`

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move:
        limits = self.fixed_limits or limits
        if limits.is_empty():
            limits = FALLBACK_LIMITS
        result = self._engine.play(
            board,
            chess.engine.Limit(time=limits.movetime, depth=limits.depth, nodes=limits.nodes),
            game=self._game,
        )
        if result.move is None:
            raise chess.engine.EngineError(f"{self.name} returned no move")
        return result.move

    def new_game(self) -> None:
        self._game = object()

    def close(self) -> None:
        try:
            self._engine.quit()
        except chess.engine.EngineTerminatedError:
            pass

"""Headless games: two engines, one board, a record of what happened."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import chess
import chess.pgn

from .engines.base import Engine, Limits
from .rules import outcome, termination_text

DEFAULT_LIMITS = Limits(movetime=0.1)

# Our detailed reasons map to the PGN standard's coarse Termination values.
_PGN_TERMINATION = {"max plies": "adjudication", "illegal move": "rules infraction"}


@dataclass
class GameRecord:
    white: str
    black: str
    result: str  # "1-0", "0-1", "1/2-1/2", or "*" if unfinished
    termination: str  # "checkmate", "threefold repetition", "max plies", ...
    moves: list[chess.Move] = field(default_factory=list)
    start_fen: str = chess.STARTING_FEN
    detail: str = ""  # e.g. the illegal move that was attempted
    opening_plies: int = 0  # leading moves that came from an opening book, not the engines

    @property
    def winner(self) -> chess.Color | None:
        return {"1-0": chess.WHITE, "0-1": chess.BLACK}.get(self.result)

    def final_board(self) -> chess.Board:
        board = chess.Board(self.start_fen)
        for move in self.moves:
            board.push(move)
        return board

    def to_pgn(self, **headers: str) -> chess.pgn.Game:
        board = chess.Board(self.start_fen)
        game = chess.pgn.Game.from_board(board)  # sets FEN/SetUp for non-standard starts
        node: chess.pgn.GameNode = game
        for move in self.moves:
            node = node.add_variation(move)
        game.headers["Event"] = headers.pop("Event", "chess-platform game")
        game.headers["Date"] = dt.date.today().strftime("%Y.%m.%d")
        game.headers["White"] = self.white
        game.headers["Black"] = self.black
        game.headers["Result"] = self.result
        if self.result != "*":
            game.headers["Termination"] = _PGN_TERMINATION.get(self.termination, "normal")
        reason = f"{self.termination}: {self.detail}" if self.detail else self.termination
        game.headers["TerminationDetail"] = reason
        for key, value in headers.items():
            game.headers[key] = value
        return game

    def pgn(self, **headers: str) -> str:
        return str(self.to_pgn(**headers))


def play_game(
    white: Engine,
    black: Engine,
    *,
    start_fen: str | None = None,
    opening: Sequence[chess.Move] = (),
    limits: Limits = DEFAULT_LIMITS,
    max_plies: int | None = None,
    on_move: Callable[[chess.Board, chess.Move], None] | None = None,
) -> GameRecord:
    """Play one game to the end.

    `opening` moves are played from `start_fen` before the engines take over.
    They stay in the move history (so engines and the PGN see them) and don't
    count toward `max_plies`. A game that reaches `max_plies` engine moves is
    adjudicated a draw. An engine that returns an illegal move loses on the
    spot. Claimable draws are adjudicated immediately (see `rules.outcome`).
    """
    board = chess.Board(start_fen) if start_fen else chess.Board()
    start = board.fen()
    for move in opening:
        if not board.is_legal(move):
            raise ValueError(f"illegal opening move {move.uci()} in {board.fen()}")
        board.push(move)
    white.new_game()
    if black is not white:
        black.new_game()

    record = GameRecord(
        white=white.name,
        black=black.name,
        result="*",
        termination="",
        start_fen=start,
        opening_plies=len(opening),
    )
    plies = 0
    while True:
        result = outcome(board)
        if result is not None:
            record.result = result.result()
            record.termination = termination_text(result.termination)
            break
        if max_plies is not None and plies >= max_plies:
            record.result, record.termination = "1/2-1/2", "max plies"
            break

        mover = white if board.turn == chess.WHITE else black
        move = mover.choose(board.copy(), limits)
        if not board.is_legal(move):
            record.result = "0-1" if board.turn == chess.WHITE else "1-0"
            record.termination = "illegal move"
            record.detail = f"{mover.name} played {move.uci()} in {board.fen()}"
            break
        board.push(move)
        plies += 1
        if on_move is not None:
            on_move(board, move)

    record.moves = list(board.move_stack)
    return record

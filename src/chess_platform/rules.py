"""Game-end rules shared by the headless runner, the UI and the engines.

python-chess distinguishes draws that happen automatically (stalemate, fivefold
repetition, the 75-move rule) from draws a player may *claim* (threefold
repetition, the 50-move rule). Engines don't claim draws, so we adjudicate
claimable draws as soon as they arise, as match runners such as cutechess do.

`board.outcome(claim_draw=True)` would do the same, but it also checks whether a
threefold claim is possible *after* each legal move, which costs a push per
legal move on every ply. The check here looks only at the current position.
"""

from __future__ import annotations

import chess


def outcome(board: chess.Board) -> chess.Outcome | None:
    """The game's outcome if it is over (claimable draws count as over), else None."""
    result = board.outcome(claim_draw=False)
    if result is not None:
        return result
    if board.halfmove_clock >= 100:
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    return None


def termination_text(termination: chess.Termination) -> str:
    """'THREEFOLD_REPETITION' -> 'threefold repetition'."""
    return termination.name.lower().replace("_", " ")

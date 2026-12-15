"""The arena: engines play each other from fixed openings, and ratings come out."""

from .openings import Opening, builtin_openings, load_openings, sample_openings
from .ratings import Rating, expected_score, fit_ratings
from .tournament import GameResult, GameSpec, round_robin, run_games

__all__ = [
    "GameResult",
    "GameSpec",
    "Opening",
    "Rating",
    "builtin_openings",
    "expected_score",
    "fit_ratings",
    "load_openings",
    "round_robin",
    "run_games",
    "sample_openings",
]

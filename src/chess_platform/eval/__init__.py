"""Evaluation benchmarks for engines (DeepMind 10k puzzles, etc.)."""

from .puzzles import (
    Puzzle,
    PuzzleResult,
    PuzzleSummary,
    canonical_fen,
    evaluate_puzzle,
    evaluate_puzzles,
    load_puzzles,
    puzzle_fens,
    summarize,
)

__all__ = [
    "Puzzle",
    "PuzzleResult",
    "PuzzleSummary",
    "canonical_fen",
    "evaluate_puzzle",
    "evaluate_puzzles",
    "load_puzzles",
    "puzzle_fens",
    "summarize",
]

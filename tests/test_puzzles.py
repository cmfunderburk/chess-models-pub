from pathlib import Path

import chess
import pytest

from chess_platform.config import DEFAULT_PUZZLES
from chess_platform.engines.base import BaseEngine, Limits
from chess_platform.eval.puzzles import (
    Puzzle,
    canonical_fen,
    evaluate_puzzle,
    evaluate_puzzles,
    format_report,
    load_puzzles,
    puzzle_fens,
    summarize,
)


class ScriptedEngine(BaseEngine):
    """Plays predetermined UCI moves in order (for testing puzzle evaluation rules)."""

    name = "scripted"

    def __init__(self, moves: list[str]):
        self._moves = list(moves)
        self.calls = 0
        self.new_game_calls = 0

    def new_game(self) -> None:
        self.new_game_calls += 1

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move:
        move = chess.Move.from_uci(self._moves[self.calls])
        self.calls += 1
        assert board.is_legal(move)
        return move


def _two_move_puzzle() -> Puzzle:
    # Row 3 from DeepMind puzzles.csv: White blunders Qxe7, Black plays Bg2+, Ke1, Nhf3#
    return Puzzle(
        puzzle_id="00Pbs",
        rating=2106,
        fen="3r1rk1/Q3qppp/8/1ppb4/2Pn1B1n/2N3P1/PP3P2/R2R1K2 w - - 0 21",
        moves=("a7e7", "d5g2", "f1e1", "h4f3"),
    )


def test_exact_solution_and_multi_move():
    puzzle = _two_move_puzzle()
    engine = ScriptedEngine(["d5g2", "h4f3"])
    res = evaluate_puzzle(puzzle, engine)
    assert res.solved is True
    assert res.moves_played == 2
    assert res.moves_total == 2
    assert engine.calls == 2
    assert engine.new_game_calls == 1


def test_wrong_move_stops_immediately():
    puzzle = _two_move_puzzle()
    # After Qxe7, Black plays a legal non-solution move (d5c4) -> fails on move 1.
    engine = ScriptedEngine(["d5c4", "h4f3"])
    res = evaluate_puzzle(puzzle, engine)
    assert res.solved is False
    assert res.moves_played == 1
    assert engine.calls == 1


def test_second_move_failure():
    puzzle = _two_move_puzzle()
    # Right first move (Bg2+), wrong second move (Nf5 instead of Nhf3#).
    engine = ScriptedEngine(["d5g2", "h4f5"])
    res = evaluate_puzzle(puzzle, engine)
    assert res.solved is False
    assert res.moves_played == 2


def test_alternative_mate_in_one_counts_as_solved():
    # Setup: Black plays Kh8 from g8; White has both Ra8# (solution) and Rb8# (alt mate).
    puzzle = Puzzle(
        puzzle_id="alt_mate",
        rating=900,
        fen="6k1/5ppp/8/8/8/8/8/RR4K1 b - - 0 1",
        moves=("g8h8", "a1a8"),
    )
    engine = ScriptedEngine(["b1b8"])  # Rb8# differs from solution a1a8, still mates!
    res = evaluate_puzzle(puzzle, engine)
    assert res.solved is True
    assert res.moves_played == 1


def test_load_puzzles_and_dedup_fens(tmp_path: Path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "PuzzleId,Rating,PGN,Solution,FEN,Moves\n"
        "p1,1200,1. e4 e5,Nf3 Nc6,rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2,"
        "g1f3 b8c6\n",
        encoding="utf-8",
    )
    puzzles = load_puzzles(csv_file)
    assert len(puzzles) == 1
    assert puzzles[0].puzzle_id == "p1"
    assert puzzles[0].rating == 1200
    assert puzzles[0].moves == ("g1f3", "b8c6")

    fens = puzzle_fens(puzzles, include_pgn=False)
    assert len(fens) == 3  # starting FEN + after g1f3 + after b8c6
    assert "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -" in fens

    fens_pgn = puzzle_fens(puzzles, include_pgn=True)
    assert canonical_fen(chess.Board()) in fens_pgn
    assert fens.issubset(fens_pgn)
    assert len(fens_pgn) == 5  # start, after e4, after e5, after Nf3, after Nc6


def test_summarize_and_format_report():
    p1 = Puzzle("a", 800, "6k1/5ppp/8/8/8/8/8/RR4K1 b - - 0 1", ("g8h8", "a1a8"))
    p2 = Puzzle("b", 2106, _two_move_puzzle().fen, _two_move_puzzle().moves)
    engine = ScriptedEngine(["a1a8", "d5c4"])
    results = evaluate_puzzles(engine, [p1, p2])
    summary = summarize("Scripted", "scripted", results, wall_s=0.1)
    assert summary.solved == 1
    assert summary.total == 2
    assert summary.accuracy == 0.5
    assert summary.engine_moves == 2
    by_band = {b.label: b for b in summary.bands}
    assert by_band["<1000"].solved == 1 and by_band["<1000"].total == 1
    assert by_band["1800-2199"].solved == 0 and by_band["1800-2199"].total == 1
    report = format_report([summary])
    assert "50.00%" in report and "Scripted" in report


@pytest.mark.skipif(not DEFAULT_PUZZLES.exists(), reason="DeepMind puzzles.csv not downloaded")
def test_deepmind_puzzles_dataset_integrity():
    puzzles = load_puzzles(DEFAULT_PUZZLES)
    assert len(puzzles) == 10_000
    for p in puzzles[:100]:
        board = chess.Board(p.fen)
        assert len(p.moves) >= 2 and len(p.moves) % 2 == 0
        for uci in p.moves:
            move = chess.Move.from_uci(uci)
            assert board.is_legal(move)
            board.push(move)

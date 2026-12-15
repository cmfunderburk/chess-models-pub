import chess
import pytest

from chess_platform.engines import (
    Engine,
    GreedyEngine,
    Limits,
    RandomEngine,
    is_human,
    make_engine,
    parse_spec,
)
from chess_platform.engines.material import material_balance
from chess_platform.rules import outcome

NO_LIMITS = Limits()


def test_engines_satisfy_protocol():
    assert isinstance(RandomEngine(), Engine)
    assert isinstance(GreedyEngine(), Engine)


def test_random_is_legal_and_seeded():
    board = chess.Board()
    moves_a = [RandomEngine(seed=7).choose(board, NO_LIMITS) for _ in range(3)]
    moves_b = [RandomEngine(seed=7).choose(board, NO_LIMITS) for _ in range(3)]
    assert moves_a == moves_b
    assert all(board.is_legal(m) for m in moves_a)


def test_engines_leave_board_unchanged():
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    before = (board.fen(), list(board.move_stack))
    for engine in (RandomEngine(seed=1), GreedyEngine(seed=1)):
        engine.choose(board, NO_LIMITS)
        assert (board.fen(), list(board.move_stack)) == before


def test_material_balance():
    assert material_balance(chess.Board(), chess.WHITE) == 0
    board = chess.Board("4k3/8/8/8/8/8/8/R3K2Q w - - 0 1")
    assert material_balance(board, chess.WHITE) == 14
    assert material_balance(board, chess.BLACK) == -14


def test_greedy_takes_hanging_queen():
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert GreedyEngine(seed=0).choose(board, NO_LIMITS) == chess.Move.from_uci("d1d5")


def test_greedy_prefers_mate_over_material():
    # Rxb1 wins a knight; Ra8 is back-rank mate.
    board = chess.Board("6k1/5ppp/8/8/8/8/8/Rn4K1 w - - 0 1")
    assert GreedyEngine(seed=0).choose(board, NO_LIMITS) == chess.Move.from_uci("a1a8")


def test_greedy_avoids_stalemate_when_winning():
    # Qg7 mates; Qg6 and Qf7 would stalemate. Greedy must never pick a stalemate.
    board = chess.Board("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1")
    for seed in range(20):
        board_after = board.copy()
        board_after.push(GreedyEngine(seed=seed).choose(board, NO_LIMITS))
        assert not board_after.is_stalemate()


def test_outcome_adjudicates_claimable_draws():
    board = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        assert outcome(board) is None
        board.push_uci(uci)
    result = outcome(board)
    assert result is not None
    assert result.termination == chess.Termination.THREEFOLD_REPETITION

    board = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 100 80")
    assert outcome(board).termination == chess.Termination.FIFTY_MOVES


def test_outcome_mate_beats_fifty_move_rule():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 80")
    board.push_uci("a1a8")
    assert outcome(board).termination == chess.Termination.CHECKMATE


def test_parse_spec():
    assert parse_spec("stockfish:skill=3, depth=2") == ("stockfish", {"skill": "3", "depth": "2"})
    assert parse_spec("Random") == ("random", {})
    assert is_human("human") and not is_human("greedy")
    with pytest.raises(ValueError):
        parse_spec("stockfish:skill")


def test_make_engine_rejects_bad_specs():
    with pytest.raises(ValueError):
        make_engine("nonsense")
    with pytest.raises(ValueError):
        make_engine("random:depth=3")
    with pytest.raises(ValueError):
        make_engine("human")
    assert make_engine("greedy:seed=3").name == "greedy"

import chess

from chess_platform.engines import Limits, RandomEngine, make_engine
from chess_platform.game import play_game

from .conftest import requires_stockfish

FAST = Limits(movetime=0.02)


@requires_stockfish
def test_stockfish_finds_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    with make_engine("stockfish") as sf:
        assert sf.name.startswith("Stockfish")
        assert sf.choose(board, FAST) == chess.Move.from_uci("a1a8")


@requires_stockfish
def test_stockfish_beats_random_and_labels_options():
    with make_engine("stockfish:skill=5") as sf:
        assert sf.name.endswith("(skill 5)")
        record = play_game(RandomEngine(seed=0), sf, limits=FAST)
        assert record.result == "0-1"


@requires_stockfish
def test_fixed_limits_override_caller():
    board = chess.Board()
    with make_engine("stockfish:depth=1") as sf:
        assert sf.fixed_limits == Limits(depth=1)
        assert board.is_legal(sf.choose(board, Limits(movetime=100)))  # 100 s if not overridden

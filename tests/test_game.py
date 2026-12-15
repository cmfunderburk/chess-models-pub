import io

import chess
import chess.pgn

from chess_platform.engines import BaseEngine, GreedyEngine, Limits, RandomEngine
from chess_platform.game import play_game


def test_random_games_finish_and_round_trip_through_pgn():
    for seed in range(5):
        record = play_game(RandomEngine(seed=seed), RandomEngine(seed=seed + 100))
        assert record.result in {"1-0", "0-1", "1/2-1/2"}
        assert record.termination
        board = record.final_board()
        assert board.is_game_over(claim_draw=True)

        parsed = chess.pgn.read_game(io.StringIO(record.pgn()))
        assert parsed is not None
        assert list(parsed.mainline_moves()) == record.moves
        assert parsed.headers["Result"] == record.result


def test_greedy_beats_random():
    wins = 0
    for seed in range(6):
        greedy, rand = GreedyEngine(seed=seed), RandomEngine(seed=seed)
        white, black = (greedy, rand) if seed % 2 == 0 else (rand, greedy)
        record = play_game(white, black)
        wins += record.winner == (chess.WHITE if white is greedy else chess.BLACK)
    assert wins >= 5


def test_start_fen_and_max_plies():
    fen = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"
    record = play_game(RandomEngine(seed=1), RandomEngine(seed=2), start_fen=fen, max_plies=4)
    assert record.start_fen == fen
    assert len(record.moves) <= 4
    if len(record.moves) == 4:
        assert (record.result, record.termination) == ("1/2-1/2", "max plies")
    game = record.to_pgn()
    assert game.headers["FEN"] == fen


def test_illegal_move_forfeits():
    class Cheater(BaseEngine):
        name = "cheater"

        def choose(self, board, limits):
            return chess.Move.from_uci("e2e5")

    record = play_game(Cheater(), RandomEngine(seed=0))
    assert record.result == "0-1"
    assert record.termination == "illegal move"
    assert "e2e5" in record.detail
    assert record.to_pgn().headers["Termination"] == "rules infraction"


def test_engines_get_a_copy_with_history():
    class Vandal(BaseEngine):
        name = "vandal"

        def __init__(self):
            self.seen = []

        def choose(self, board, limits):
            self.seen.append(len(board.move_stack))
            move = next(iter(board.legal_moves))
            board.clear()  # wreck the copy; the real game must not notice
            return move

    white, black = Vandal(), Vandal()
    record = play_game(white, black, max_plies=6, limits=Limits())
    assert (white.seen, black.seen) == ([0, 2, 4], [1, 3, 5])
    assert len(record.moves) == 6
    assert record.final_board().move_stack == record.moves

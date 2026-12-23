import json
from collections import Counter

import chess
import pytest

from chess_platform.arena.cli import arena_main, read_results
from chess_platform.arena.openings import (
    BUILTIN,
    builtin_openings,
    load_openings,
    sample_openings,
)
from chess_platform.arena.tournament import round_robin, run_games
from chess_platform.engines import Limits, RandomEngine
from chess_platform.game import play_game

FAST = Limits(movetime=0.01)


def test_builtin_book():
    book = builtin_openings()
    assert len(book) == len(BUILTIN) >= 30
    assert len({o.name for o in book}) == len(book)
    assert len({o.board().fen() for o in book}) == len(book)
    for opening in book:
        assert 8 <= len(opening.moves) <= 10
        assert opening.board().outcome() is None


def test_load_epd_fen_and_pgn(tmp_path):
    epd = tmp_path / "book.epd"
    epd.write_text(
        "# comment\n"
        'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - c0 "e4";\n'
        "\n"
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2\n"
    )
    openings = load_openings(epd)
    assert [o.name for o in openings] == ["book #1", "book #2"]
    assert openings[0].board().turn == chess.BLACK
    assert openings[1].board().fullmove_number == 2

    pgn = tmp_path / "lines.pgn"
    pgn.write_text('[Opening "Ruy"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 *\n\n1. d4 d5 *\n')
    openings = load_openings(pgn)
    assert [o.name for o in openings] == ["Ruy", "lines #2"]
    assert len(openings[0].moves) == 5

    bad = tmp_path / "bad.epd"
    bad.write_text("not a position\n")
    with pytest.raises(ValueError):
        load_openings(bad)


def test_sample_openings_is_seeded():
    book = builtin_openings()
    assert sample_openings(book, 5, seed=1) == sample_openings(book, 5, seed=1)
    assert len(sample_openings(book, 5, seed=1)) == 5
    assert sample_openings(book, None, seed=1) == book


def test_play_game_from_opening():
    opening = builtin_openings()[0]
    record = play_game(
        RandomEngine(seed=0), RandomEngine(seed=1), opening=opening.moves, max_plies=6
    )
    assert record.moves[: len(opening.moves)] == list(opening.moves)
    assert record.opening_plies == len(opening.moves)
    assert len(record.moves) - record.opening_plies <= 6


def test_round_robin_balances_colours():
    openings = builtin_openings()[:3]
    games = round_robin(["a", "b", "c"], openings, FAST)
    assert len(games) == 3 * 3 * 2
    assert [g.round for g in games] == list(range(1, len(games) + 1))
    whites = Counter((g.white, g.opening.name) for g in games)
    blacks = Counter((g.black, g.opening.name) for g in games)
    assert whites == blacks  # every player has each opening as often with each colour
    with pytest.raises(ValueError):
        round_robin(["a", "a"], openings, FAST)


@pytest.mark.parametrize("workers", [1, 2])
def test_run_games(workers):
    games = round_robin(["random:seed=1", "greedy:seed=2"], builtin_openings()[:2], FAST, 40)
    seen = []
    results = run_games(games, workers=workers, on_result=seen.append)
    assert [r.spec.round for r in results] == [1, 2, 3, 4]
    assert len(seen) == 4
    for result in results:
        assert result.record.result in {"1-0", "0-1", "1/2-1/2"}
        assert result.record.white == result.spec.white.split(":")[0]


def test_worker_failure_raises():
    games = round_robin(["random", "uci:path=/nonexistent/engine"], builtin_openings()[:1], FAST)
    with pytest.raises(RuntimeError, match="failed in a worker"):
        run_games(games, workers=2)


def test_arena_cli_writes_outputs(tmp_path, capsys):
    out = tmp_path / "run"
    argv = ["random:seed=1", "greedy:seed=2", "--openings", "2", "--workers", "2"]
    argv += ["--movetime", "0.01", "--max-plies", "60", "--out", str(out), "-q"]
    assert arena_main(argv) == 0
    lines = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    assert len(lines) == 4
    assert {line["white"] for line in lines} == {"random:seed=1", "greedy:seed=2"}
    assert len(read_results([out / "results.jsonl"])) == 4
    assert len(read_results([out / "games.pgn"])) == 4
    assert "greedy:seed=2" in (out / "standings.txt").read_text()
    assert json.loads((out / "config.json").read_text())["games"] == 4
    assert "WhiteEngine" in (out / "games.pgn").read_text()


def test_arena_cli_rejects_bad_spec(tmp_path):
    with pytest.raises(SystemExit):
        arena_main(["random", "nonsense", "--out", str(tmp_path)])


def test_build_book_from_eval_db(tmp_path):
    import chess
    import numpy as np

    from chess_platform.arena.build_book import build_from_eval_db
    from chess_platform.nn.moves import NO_MOVE, pack_board
    from chess_platform.train.eval_db import RECORD_DTYPE

    fens = [
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "rnbqkb1r/pp2pppp/3p1n2/2p5/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 4",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5",
        # Below |cp| threshold (filtered out)
        chess.STARTING_FEN,
        # Too few pieces (filtered out)
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    ]
    cps = [110, -130, 95, -155, 25, 120]
    recs = np.zeros(len(fens), dtype=RECORD_DTYPE)
    for i, (fen, cp) in enumerate(zip(fens, cps, strict=True)):
        bd, fl = pack_board(chess.Board(fen))
        recs[i]["board"] = bd
        recs[i]["flags"] = fl
        recs[i]["depth"] = 22
        recs[i]["moves"] = (0, 1, NO_MOVE)
        recs[i]["cps"] = (cp, cp - 40, 0)

    bin_path = tmp_path / "valid.bin"
    recs.tofile(bin_path)
    out_epd = tmp_path / "uho.epd"
    written = build_from_eval_db(
        bin_path,
        count=4,
        min_abs_cp=90,
        max_abs_cp=160,
        min_pieces=26,
        require_queens=True,
        min_depth=20,
        max_pv_gap=150,
        seed=0,
        out=out_epd,
    )
    assert written == out_epd
    ops = load_openings(out_epd)
    assert len(ops) == 4
    turns = [op.board().turn for op in ops]
    assert turns.count(chess.WHITE) == 2 and turns.count(chess.BLACK) == 2

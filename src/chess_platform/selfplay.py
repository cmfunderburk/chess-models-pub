"""chess-selfplay: run headless games between two engines.

    chess-selfplay random greedy --games 20
    chess-selfplay greedy stockfish:depth=1 --games 10 --pgn runs/greedy-sf.pgn
    chess-selfplay stockfish:skill=0 stockfish:skill=5 --movetime 0.05

Colours alternate each game unless --no-swap is given. For openings and
ratings, use chess-arena.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import chess

from .cli_common import add_limit_args, limits_from_args
from .engines import make_engine
from .game import play_game


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chess-selfplay", description=__doc__.split("\n")[0])
    parser.add_argument("engine_a", help="engine spec, e.g. random, greedy, stockfish:skill=3")
    parser.add_argument("engine_b", help="engine spec")
    parser.add_argument("--games", "-n", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=400, help="adjudicate as draw after this")
    parser.add_argument("--start-fen", default=None)
    parser.add_argument("--no-swap", action="store_true", help="engine_a always plays white")
    parser.add_argument("--pgn", type=Path, default=None, help="append games to this PGN file")
    parser.add_argument("--quiet", "-q", action="store_true")
    add_limit_args(parser, default_movetime=0.1)
    args = parser.parse_args(argv)
    limits = limits_from_args(args)

    a = make_engine(args.engine_a)
    b = make_engine(args.engine_b)
    score = {"win": 0, "draw": 0, "loss": 0}  # from engine_a's side
    if args.pgn:
        args.pgn.parent.mkdir(parents=True, exist_ok=True)
    try:
        for i in range(args.games):
            a_white = args.no_swap or i % 2 == 0
            white, black = (a, b) if a_white else (b, a)
            t0 = time.perf_counter()
            record = play_game(
                white, black, start_fen=args.start_fen, limits=limits, max_plies=args.max_plies
            )
            elapsed = time.perf_counter() - t0
            if record.winner is None:
                score["draw"] += 1
            elif record.winner == (chess.WHITE if a_white else chess.BLACK):
                score["win"] += 1
            else:
                score["loss"] += 1
            if not args.quiet:
                print(
                    f"game {i + 1:>3}: {record.white} vs {record.black}  {record.result:<7}"
                    f" {record.termination}, {len(record.moves)} plies, {elapsed:.1f}s"
                )
            if args.pgn:
                with args.pgn.open("a") as f:
                    f.write(record.pgn(Event="chess-selfplay", Round=str(i + 1)) + "\n\n")
    finally:
        a.close()
        b.close()

    n = max(1, sum(score.values()))
    points = score["win"] + 0.5 * score["draw"]
    print(
        f"\n{a.name} vs {b.name}: +{score['win']} ={score['draw']} -{score['loss']}"
        f"  ({points}/{n}, {100 * points / n:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

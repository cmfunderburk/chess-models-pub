"""chess-play: interactive pygame-ce board to play against a model or watch engines.

    uv run --extra ui chess-play --black transformer:model=lp-8x4r,device=cpu
    uv run --extra ui chess-play --white transformer:model=lp-8x4r,top_k=3 --black human
    uv run --extra ui chess-play --white greedy --black stockfish:skill=3 --movetime 0.3

Engine specs are described in `chess_platform.engines.registry`.
"""

from __future__ import annotations

import argparse
import sys

from .cli_common import add_limit_args, limits_from_args
from .engines import is_human, make_engine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chess-play", description="Play or watch a game.")
    parser.add_argument("--white", default="human", help="'human' or an engine spec")
    parser.add_argument(
        "--black",
        default="transformer:model=lp-8x4r,device=cpu",
        help="'human' or an engine spec",
    )
    parser.add_argument("--fen", default=None, help="start from this position")
    parser.add_argument("--flip", action="store_true", help="show the board from black's side")
    parser.add_argument(
        "--delay", type=float, default=0.4, help="minimum seconds between moves when watching"
    )
    add_limit_args(parser, default_movetime=0.5)
    args = parser.parse_args(argv)
    limits = limits_from_args(args)

    try:
        from .ui.app import ChessApp  # imported late so --help doesn't require pygame-ce
    except ModuleNotFoundError as exc:
        if exc.name == "pygame":
            print(
                "chess-play requires the optional UI dependency `pygame-ce`.\n"
                "Install it with: uv sync --extra ui",
                file=sys.stderr,
            )
            return 2
        raise

    white = None if is_human(args.white) else make_engine(args.white)
    black = None if is_human(args.black) else make_engine(args.black)
    app = ChessApp(
        white,
        black,
        limits=limits,
        start_fen=args.fen,
        flipped=True if args.flip else None,
        watch_delay=args.delay,
    )
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

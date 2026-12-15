"""chess-arena: round-robin tournaments with ratings.  chess-ratings: refit ratings from files.

    chess-arena random greedy stockfish:depth=1 --openings 6
    chess-arena greedy stockfish:elo=1320 stockfish:skill=0 --anchor stockfish:elo=1320
    chess-ratings runs/arena/*/results.jsonl --anchor stockfish:elo=1320

Each run writes to its own directory (default runs/arena/<timestamp>/):
    games.pgn       every game; White/Black are the engine specs
    results.jsonl   one line per game, written as games finish
    standings.txt   ratings and the pairwise score table
    config.json     the run's settings
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

import chess.pgn

from ..cli_common import add_limit_args, limits_from_args
from ..engines import make_engine, parse_spec
from .openings import builtin_openings, load_openings, sample_openings
from .ratings import fit_ratings, format_score_matrix, format_table
from .tournament import GameResult, round_robin, run_games

SCORES = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def _add_anchor_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--anchor", help="player whose rating is fixed (default: mean is 0)")
    parser.add_argument(
        "--anchor-rating",
        type=float,
        default=None,
        help="the anchor's rating (default: its elo=N if it has one, else 0)",
    )
    parser.add_argument(
        "--prior-draws", type=float, default=1.0, help="virtual draws per pairing (see ratings.py)"
    )


def _anchor_rating(args: argparse.Namespace) -> float:
    if args.anchor_rating is not None:
        return args.anchor_rating
    if args.anchor:
        elo = parse_spec(args.anchor)[1].get("elo")
        if elo is not None:
            return float(elo)
    return 0.0


def standings(results: list[tuple[str, str, float]], args: argparse.Namespace) -> str:
    ratings = fit_ratings(
        results,
        anchor=args.anchor,
        anchor_rating=_anchor_rating(args),
        prior_draws=args.prior_draws,
    )
    return format_table(ratings) + "\n\n" + format_score_matrix(results, ratings)


# ---- chess-arena -----------------------------------------------------------


def arena_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chess-arena",
        description="Round-robin tournament: every pair plays each opening with both colours.",
    )
    parser.add_argument("players", nargs="+", help="engine specs, e.g. greedy stockfish:skill=3")
    parser.add_argument(
        "--openings", type=int, default=12, help="how many openings to sample (default 12)"
    )
    parser.add_argument("--all-openings", action="store_true", help="use the whole book")
    parser.add_argument("--book", type=Path, help="EPD/FEN or PGN opening file (default: built-in)")
    parser.add_argument("--seed", type=int, default=0, help="opening sample seed")
    parser.add_argument("--max-plies", type=int, default=400, help="adjudicate as draw after this")
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel games"
    )
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--quiet", "-q", action="store_true")
    add_limit_args(parser, default_movetime=0.1)
    _add_anchor_args(parser)
    args = parser.parse_args(argv)

    if len(args.players) < 2:
        parser.error("need at least two players")
    if args.anchor and args.anchor not in args.players:
        parser.error(f"anchor {args.anchor!r} is not one of the players")
    for spec in args.players:  # fail on a bad spec now, not inside a worker
        try:
            make_engine(spec).close()
        except (ValueError, OSError) as exc:
            parser.error(f"{spec!r}: {exc}")
    limits = limits_from_args(args)
    book = load_openings(args.book) if args.book else builtin_openings()
    openings = sample_openings(book, None if args.all_openings else args.openings, args.seed)
    games = round_robin(args.players, openings, limits, args.max_plies)

    out = args.out or Path("runs/arena") / f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "players": args.players,
        "limits": {k: v for k, v in vars(limits).items() if v is not None},
        "max_plies": args.max_plies,
        "book": str(args.book) if args.book else "builtin",
        "openings": [o.name for o in openings],
        "games": len(games),
        "workers": args.workers,
        "argv": sys.argv[1:] if argv is None else argv,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"{len(args.players)} players, {len(openings)} openings, {len(games)} games, "
        f"{args.workers} workers -> {out}"
    )

    finished: list[tuple[str, str, float]] = []
    done = 0
    pgn_file = (out / "games.pgn").open("a")
    jsonl_file = (out / "results.jsonl").open("a")

    def on_result(result: GameResult) -> None:
        nonlocal done
        done += 1
        spec, record = result.spec, result.record
        engines = {"WhiteEngine": record.white, "BlackEngine": record.black}
        record.white, record.black = spec.white, spec.black  # name players by spec
        pgn = record.pgn(
            Event="chess-arena", Round=str(spec.round), Opening=spec.opening.name, **engines
        )
        pgn_file.write(pgn + "\n\n")
        pgn_file.flush()
        line = {
            "round": spec.round,
            "white": spec.white,
            "black": spec.black,
            "white_engine": engines["WhiteEngine"],
            "black_engine": engines["BlackEngine"],
            "result": record.result,
            "termination": record.termination,
            "opening": spec.opening.name,
            "plies": len(record.moves) - record.opening_plies,
            "seconds": round(result.seconds, 2),
        }
        jsonl_file.write(json.dumps(line) + "\n")
        jsonl_file.flush()
        if result.white_score is not None:
            finished.append((spec.white, spec.black, result.white_score))
        if not args.quiet:
            print(
                f"[{done:>4}/{len(games)}] {spec.white} vs {spec.black}: "
                f"{record.result} {record.termination}, {line['plies']} plies "
                f"({spec.opening.name})",
                flush=True,
            )

    interrupted = False
    try:
        run_games(games, workers=args.workers, on_result=on_result)
    except KeyboardInterrupt:
        interrupted = True
        print(f"\ninterrupted after {done} of {len(games)} games")
    finally:
        pgn_file.close()
        jsonl_file.close()

    if finished:
        table = standings(finished, args)
        (out / "standings.txt").write_text(table + "\n")
        print("\n" + table)
    print(f"\nwrote {out}")
    return 130 if interrupted else 0


# ---- chess-ratings ---------------------------------------------------------


def read_results(paths: Iterable[Path]) -> list[tuple[str, str, float]]:
    results = []
    for path in paths:
        if path.suffix == ".jsonl":
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row["result"] in SCORES:
                        results.append((row["white"], row["black"], SCORES[row["result"]]))
        else:
            with path.open() as f:
                while (headers := chess.pgn.read_headers(f)) is not None:
                    result = headers.get("Result")
                    if result in SCORES:
                        results.append((headers["White"], headers["Black"], SCORES[result]))
    return results


def ratings_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chess-ratings", description="Fit Elo ratings from arena results or PGN files."
    )
    parser.add_argument("files", nargs="+", type=Path, help="results.jsonl or .pgn files")
    _add_anchor_args(parser)
    args = parser.parse_args(argv)
    results = read_results(args.files)
    if not results:
        parser.error("no finished games found")
    print(f"{len(results)} games\n")
    print(standings(results, args))
    return 0

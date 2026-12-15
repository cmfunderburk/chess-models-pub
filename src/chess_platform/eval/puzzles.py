"""DeepMind searchless_chess 10,000-puzzle benchmark.

Follows the exact scoring rule of `google-deepmind/searchless_chess/src/puzzles.py`:
- Start from the puzzle position (after the PGN / at `FEN`).
- `moves[0], moves[2], ...` are the opponent's setup move and replies (applied automatically).
- `moves[1], moves[3], ...` are the moves the engine must find.
- Any move that differs from the solution fails *unless* it delivers immediate checkmate
  (matching Lichess's puzzle rule that all mate-in-1 moves are accepted).

Also provides `puzzle_fens()` to extract canonical 4-field FENs (matching the Lichess Eval
DB's key format) so training pipelines can strictly exclude every puzzle position.

    uv run chess-puzzles transformer:path=data/models/lp-8x4r.pt,device=cpu
    uv run chess-puzzles transformer:path=data/models/lp-8x4r.pt --limit 500
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from ..cli_common import add_limit_args, limits_from_args
from ..config import puzzles_path
from ..engines import Engine, Limits, make_engine

RATING_BANDS: tuple[tuple[str, int, int], ...] = (
    ("<1000", 0, 1000),
    ("1000-1399", 1000, 1400),
    ("1400-1799", 1400, 1800),
    ("1800-2199", 1800, 2200),
    ("2200+", 2200, 100_000),
)
NO_LIMITS = Limits()


@dataclass(frozen=True)
class Puzzle:
    puzzle_id: str
    rating: int
    fen: str
    moves: tuple[str, ...]
    pgn: str = ""


@dataclass(frozen=True)
class PuzzleResult:
    puzzle_id: str
    rating: int
    solved: bool
    moves_played: int
    moves_total: int
    move_times_s: tuple[float, ...]

    @property
    def elapsed_s(self) -> float:
        return sum(self.move_times_s)


@dataclass(frozen=True)
class BandStats:
    label: str
    solved: int
    total: int

    @property
    def accuracy(self) -> float:
        return self.solved / self.total if self.total else 0.0


@dataclass(frozen=True)
class PuzzleSummary:
    name: str
    spec: str
    solved: int
    total: int
    accuracy: float
    ci95: float
    engine_moves: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    wall_s: float
    bands: tuple[BandStats, ...]


def canonical_fen(board: chess.Board) -> str:
    """4-field FEN (placement, turn, castling, legal en-passant) matching Lichess Eval DB."""
    return board.epd()


def load_puzzles(path: Path | None = None, limit: int | None = None) -> list[Puzzle]:
    """Load puzzles from DeepMind's `puzzles.csv` (or any Lichess-schema puzzle CSV)."""
    csv_path = path if path is not None else puzzles_path()
    puzzles: list[Puzzle] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            puzzles.append(
                Puzzle(
                    puzzle_id=row["PuzzleId"],
                    rating=int(row["Rating"]),
                    fen=row["FEN"],
                    moves=tuple(row["Moves"].split()),
                    pgn=row.get("PGN", ""),
                )
            )
            if limit is not None and len(puzzles) >= limit:
                break
    return puzzles


def _starting_board(puzzle: Puzzle, *, from_pgn: bool) -> chess.Board:
    if from_pgn and puzzle.pgn:
        game = chess.pgn.read_game(io.StringIO(puzzle.pgn))
        if game is None:
            raise ValueError(f"failed to parse PGN for puzzle {puzzle.puzzle_id}")
        return game.end().board()
    return chess.Board(puzzle.fen)


def puzzle_fens(puzzles: Sequence[Puzzle], *, include_pgn: bool = False) -> set[str]:
    """All canonical 4-field FENs appearing in `puzzles`, for training-set deduplication.

    Always includes the starting `FEN` and every position reached along `Moves`. With
    `include_pgn=True`, also replays each puzzle's full `PGN` so no position from the
    source game can leak into training.
    """
    fens: set[str] = set()
    for puzzle in puzzles:
        if include_pgn and puzzle.pgn:
            game = chess.pgn.read_game(io.StringIO(puzzle.pgn))
            if game is not None:
                b = game.board()
                fens.add(canonical_fen(b))
                for move in game.mainline_moves():
                    b.push(move)
                    fens.add(canonical_fen(b))
                board = b
            else:
                board = chess.Board(puzzle.fen)
                fens.add(canonical_fen(board))
        else:
            board = chess.Board(puzzle.fen)
            fens.add(canonical_fen(board))
        for uci in puzzle.moves:
            board.push(chess.Move.from_uci(uci))
            fens.add(canonical_fen(board))
    return fens


def evaluate_puzzle(
    puzzle: Puzzle,
    engine: Engine,
    limits: Limits = NO_LIMITS,
    *,
    from_pgn: bool = False,
) -> PuzzleResult:
    """Evaluate `engine` on a single puzzle using DeepMind's exact scoring rules."""
    board = _starting_board(puzzle, from_pgn=from_pgn)
    engine.new_game()
    moves_total = len(puzzle.moves) // 2
    move_times: list[float] = []

    for idx, expected_uci in enumerate(puzzle.moves):
        if idx % 2 == 1:
            t0 = time.perf_counter()
            predicted = engine.choose(board, limits)
            move_times.append(time.perf_counter() - t0)
            if predicted.uci() != expected_uci:
                board.push(predicted)
                return PuzzleResult(
                    puzzle_id=puzzle.puzzle_id,
                    rating=puzzle.rating,
                    solved=board.is_checkmate(),
                    moves_played=len(move_times),
                    moves_total=moves_total,
                    move_times_s=tuple(move_times),
                )
        board.push(chess.Move.from_uci(expected_uci))

    return PuzzleResult(
        puzzle_id=puzzle.puzzle_id,
        rating=puzzle.rating,
        solved=True,
        moves_played=len(move_times),
        moves_total=moves_total,
        move_times_s=tuple(move_times),
    )


def evaluate_puzzles(
    engine: Engine,
    puzzles: Sequence[Puzzle],
    limits: Limits = NO_LIMITS,
    *,
    from_pgn: bool = False,
    progress_every: int = 0,
) -> list[PuzzleResult]:
    """Run `engine` on all `puzzles`, optionally printing periodic progress to stderr."""
    results: list[PuzzleResult] = []
    solved = 0
    t0 = time.perf_counter()
    total = len(puzzles)
    for i, puzzle in enumerate(puzzles, 1):
        res = evaluate_puzzle(puzzle, engine, limits, from_pgn=from_pgn)
        results.append(res)
        if res.solved:
            solved += 1
        if progress_every and (i % progress_every == 0 or i == total):
            elapsed = time.perf_counter() - t0
            eta = elapsed / i * (total - i)
            print(
                f"  [{engine.name}] {i:,}/{total:,}  "
                f"solved {solved / i:6.2%}  ({elapsed:.1f}s elapsed, eta {eta:.0f}s)",
                file=sys.stderr,
                flush=True,
            )
    return results


def summarize(
    name: str,
    spec: str,
    results: Sequence[PuzzleResult],
    wall_s: float = 0.0,
) -> PuzzleSummary:
    total = len(results)
    solved = sum(r.solved for r in results)
    acc = solved / total if total else 0.0
    ci95 = 1.96 * math.sqrt(acc * (1.0 - acc) / total) if total else 0.0

    times_ms = np.array([t * 1000.0 for r in results for t in r.move_times_s], dtype=np.float64)
    if len(times_ms):
        mean_ms = float(times_ms.mean())
        p50_ms = float(np.percentile(times_ms, 50))
        p95_ms = float(np.percentile(times_ms, 95))
    else:
        mean_ms = p50_ms = p95_ms = 0.0

    bands = []
    for label, lo, hi in RATING_BANDS:
        in_band = [r for r in results if lo <= r.rating < hi]
        bands.append(
            BandStats(label=label, solved=sum(r.solved for r in in_band), total=len(in_band))
        )

    return PuzzleSummary(
        name=name,
        spec=spec,
        solved=solved,
        total=total,
        accuracy=acc,
        ci95=ci95,
        engine_moves=len(times_ms),
        mean_ms=mean_ms,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        wall_s=wall_s,
        bands=tuple(bands),
    )


def _slug(spec: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", spec).strip("_") or "engine"


def _write_run(
    out_dir: Path,
    summary: PuzzleSummary,
    results: Sequence[PuzzleResult],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(summary.spec)
    with (out_dir / f"{slug}.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            row = {
                "puzzle_id": r.puzzle_id,
                "rating": r.rating,
                "solved": r.solved,
                "moves_played": r.moves_played,
                "moves_total": r.moves_total,
                "elapsed_ms": round(r.elapsed_s * 1000.0, 3),
            }
            f.write(json.dumps(row) + "\n")


def format_report(summaries: Sequence[PuzzleSummary]) -> str:
    lines = [
        f"{'engine':34s} {'score':>8s} {'±95%':>6s} {'solved':>12s} "
        f"{'ms/mv':>7s} {'p50':>6s} {'p95':>6s} {'wall':>7s}"
    ]
    lines.append("-" * len(lines[0]))
    for s in summaries:
        lines.append(
            f"{s.name[:34]:34s} {s.accuracy:8.2%} {s.ci95:6.2%} "
            f"{f'{s.solved}/{s.total}':>12s} "
            f"{s.mean_ms:7.2f} {s.p50_ms:6.2f} {s.p95_ms:6.2f} {s.wall_s:6.1f}s"
        )
    if summaries:
        lines.append("")
        band_headers = " ".join(f"{b.label:>10s}" for b in summaries[0].bands)
        lines.append(f"{'accuracy by rating':34s} {band_headers}")
        lines.append("-" * (35 + 11 * len(summaries[0].bands)))
        for s in summaries:
            cells = " ".join(f"{b.accuracy:10.1%}" if b.total else f"{'-':>10s}" for b in s.bands)
            lines.append(f"{s.name[:34]:34s} {cells}")
        counts = " ".join(f"{f'n={b.total}':>10s}" for b in summaries[0].bands)
        lines.append(f"{'':34s} {counts}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chess-puzzles",
        description="Evaluate one or more engines on DeepMind's 10,000-puzzle benchmark.",
    )
    parser.add_argument("engines", nargs="+", help="engine spec(s), e.g. value stockfish:depth=1")
    parser.add_argument("--puzzles", type=Path, default=None, help="path to puzzles.csv")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N puzzles")
    parser.add_argument(
        "--from-pgn",
        action="store_true",
        help="reconstruct starting boards from PGN instead of FEN (preserves repetition history)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="directory to save per-puzzle JSONL results and summary.json",
    )
    parser.add_argument(
        "--progress",
        type=int,
        default=1000,
        help="print progress to stderr every N puzzles (0 to disable)",
    )
    add_limit_args(parser, default_movetime=0.05)
    args = parser.parse_args(argv)

    puzzles = load_puzzles(args.puzzles, limit=args.limit)
    limits = limits_from_args(args)
    summaries: list[PuzzleSummary] = []

    for spec in args.engines:
        engine = make_engine(spec)
        try:
            t0 = time.perf_counter()
            results = evaluate_puzzles(
                engine,
                puzzles,
                limits,
                from_pgn=args.from_pgn,
                progress_every=args.progress,
            )
            wall_s = time.perf_counter() - t0
            summary = summarize(engine.name, spec, results, wall_s=wall_s)
            summaries.append(summary)
            if args.out is not None:
                _write_run(args.out, summary, results)
        finally:
            engine.close()

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(
            json.dumps([asdict(s) for s in summaries], indent=2) + "\n",
            encoding="utf-8",
        )

    print(format_report(summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())

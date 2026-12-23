"""Build a large balanced opening book from real Lichess game positions.

The built-in book has 36 lines. Two deterministic networks replay the same game from the
same opening, so a pairing of two nets has only 72 distinct games however long the arena
runs, and the ratings describe those 36 openings rather than chess in general. This
builds a few hundred start positions instead:

1. Positions at plies 10-14 (5-7 moves each) from the chess-vision data's held-out games
   (`full.parquet`, `is_valid`), one per game, deduplicated.
2. Kept if the game's own engine eval is roughly level, then re-scored by a local
   Stockfish and kept if it is within `--min-cp..--max-cp` for White (the built-in book
   spans about -20..+90; the start position is about +25).
3. A seeded random sample of `--count` positions, written as EPD with move counters:

       <FEN> c0 "<game> ply <n> sf <cp>";

which `arena.openings.load_openings` reads (`chess-arena --book FILE --openings N`).

    uv run python -m chess_platform.arena.build_book --count 300 --workers 6

Stored positions are from the mover's point of view (mirrored when Black is to move) and
carry no en passant square; the side to move follows from the ply's parity, which `main`
checks against consecutive plies of the same games before using it.
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import numpy as np

from ..config import REPO_ROOT, stockfish_path
from ..nn.moves import NO_MOVE
from ..train.bt4_labels import record_board
from ..train.eval_db import RECORD_DTYPE

MATE_CP = 10_000


def board_from_stored(key: str, ply: int) -> chess.Board:
    """A stored mover-POV position as the real board (Black to move on odd plies)."""
    placement, castling = key.split()
    board = chess.Board(f"{placement} w {castling} - 0 1")
    if ply % 2 == 1:
        board = board.mirror()
    board.fullmove_number = ply // 2 + 1
    return board


def check_parity(table, n_pairs: int = 200) -> float:
    """Share of consecutive-ply pairs in the same game linked by one legal move under the
    parity rule. Should be ~1.0 (pairs are where the source sampled adjacent plies)."""
    game = table["game"].to_numpy(zero_copy_only=False)
    ply = table["ply"].to_numpy()
    pos = table["pos"].to_numpy(zero_copy_only=False)
    order = np.lexsort((ply, game))
    hits = tried = 0
    for a, b in zip(order[:-1], order[1:], strict=True):
        if game[a] != game[b] or ply[b] != ply[a] + 1:
            continue
        before = board_from_stored(pos[a], int(ply[a]))
        after = board_from_stored(pos[b], int(ply[b]))
        target = after.board_fen()
        linked = False
        for move in before.legal_moves:
            before.push(move)
            linked = before.board_fen() == target
            before.pop()
            if linked:
                break
        hits += linked
        tried += 1
        if tried >= n_pairs:
            break
    return hits / tried if tried else float("nan")


_engine: chess.engine.SimpleEngine | None = None


def _start_engine() -> None:
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci(str(stockfish_path()))
    _engine.configure({"Threads": 1, "Hash": 64})


def _score(job: tuple[str, int]) -> int:
    fen, depth = job
    info = _engine.analyse(chess.Board(fen), chess.engine.Limit(depth=depth))
    return info["score"].white().score(mate_score=MATE_CP)


def build_from_eval_db(
    eval_bin: Path,
    *,
    count: int = 300,
    min_abs_cp: int = 90,
    max_abs_cp: int = 160,
    min_pieces: int = 26,
    max_pieces: int = 32,
    require_queens: bool = True,
    min_depth: int = 20,
    no_check: bool = True,
    max_pv_gap: int | None = None,
    seed: int = 0,
    out: Path | None = None,
) -> Path:
    """Build an unbalanced (UHO) or balanced opening book directly from an Eval-DB `.bin` file.

    Uses the Stockfish `depth >= min_depth` evaluations already stored in `eval_bin` (e.g.
    `data/datasets/eval-d20-full/valid.bin`, strictly held out and puzzle-deduplicated), so
    building a book requires zero Stockfish compute. Positions are balanced 50/50 between
    White-to-move and Black-to-move (mirroring half the mover-POV records) and deduplicated.
    """
    if min_abs_cp < 0 or max_abs_cp < min_abs_cp:
        raise ValueError(f"invalid abs cp range: {min_abs_cp}..{max_abs_cp}")
    recs = np.memmap(eval_bin, dtype=RECORD_DTYPE, mode="r")
    cp0 = recs["cps"][:, 0].astype(np.int32)
    abs_cp = np.abs(cp0)
    mask = (recs["depth"] >= min_depth) & (abs_cp >= min_abs_cp) & (abs_cp <= max_abs_cp)
    if max_pv_gap is not None:
        has_pv2 = recs["moves"][:, 1] != NO_MOVE
        pv_gap = cp0 - recs["cps"][:, 1].astype(np.int32)
        mask &= (~has_pv2) | (pv_gap <= max_pv_gap)
    cand_idx = np.flatnonzero(mask)
    if len(cand_idx) < count:
        raise SystemExit(
            f"only {len(cand_idx)} candidates in {eval_bin} for |cp| in {min_abs_cp}..{max_abs_cp}"
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(cand_idx)
    seen_fens: set[str] = set()
    kept: list[tuple[str, int, int, int]] = []  # (fen, white_cp, depth, pieces)

    for r in order:
        rec = recs[int(r)]
        board = record_board(rec["board"], int(rec["flags"]))
        n_pcs = len(board.piece_map())
        if not (min_pieces <= n_pcs <= max_pieces):
            continue
        if require_queens and not (
            board.pieces(chess.QUEEN, chess.WHITE) and board.pieces(chess.QUEEN, chess.BLACK)
        ):
            continue
        if no_check and board.is_check():
            continue
        if not board.is_valid() or board.is_game_over():
            continue

        # Mirror every second kept position so White-to-move and Black-to-move are 50/50
        # (and White-ahead / Black-ahead are balanced even before arena color swaps).
        mover_cp = int(rec["cps"][0])
        if len(kept) % 2 == 1:
            board = board.mirror()
            white_cp = -mover_cp
        else:
            white_cp = mover_cp

        epd = board.epd()
        if epd in seen_fens:
            continue
        seen_fens.add(epd)
        kept.append((board.fen(), white_cp, int(rec["depth"]), n_pcs))
        if len(kept) >= count:
            break

    if len(kept) < count:
        raise SystemExit(
            f"only {len(kept)} positions passed filters in {eval_bin} (needed {count})"
        )

    out_path = out or (
        REPO_ROOT / "data" / "books" / f"eval-uho-{min_abs_cp}-{max_abs_cp}-{count}.epd"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf = np.array([s for _, s, _, _ in kept], dtype=np.int32)
    abs_sf = np.abs(sf)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(
            f"# {count} positions from {eval_bin.parent.name}/{eval_bin.name}, "
            f"Stockfish depth >= {min_depth}, |cp| in {min_abs_cp}..{max_abs_cp}, "
            f"pieces {min_pieces}..{max_pieces}, queens={require_queens}, seed {seed}\n"
        )
        for fen, wcp, depth, n_pcs in kept:
            f.write(f'{fen} c0 "d{depth} p{n_pcs} sf {wcp:+d}";\n')
    black = sum(chess.Board(fen).turn == chess.BLACK for fen, *_ in kept)
    print(
        f"wrote {out_path}: {len(kept)} positions, |cp| mean {abs_sf.mean():.0f} "
        f"(5/50/95%: {np.percentile(abs_sf, [5, 50, 95]).round().astype(int).tolist()}), "
        f"White POV mean {sf.mean():+.0f}, {black} with Black to move"
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="build_book", description=__doc__.split("\n")[0])
    parser.add_argument(
        "--eval-db",
        type=Path,
        default=None,
        help="Build directly from an Eval-DB .bin file (e.g. valid.bin) with zero Stockfish",
    )
    parser.add_argument("--count", type=int, default=300, help="positions in the book")
    parser.add_argument("--min-ply", type=int, default=10)
    parser.add_argument("--max-ply", type=int, default=14)
    parser.add_argument("--min-cp", type=int, default=-30, help="White POV, after re-scoring")
    parser.add_argument("--max-cp", type=int, default=80)
    parser.add_argument(
        "--min-abs-cp", type=int, default=90, help="Min |cp| for --eval-db UHO mode"
    )
    parser.add_argument(
        "--max-abs-cp", type=int, default=160, help="Max |cp| for --eval-db UHO mode"
    )
    parser.add_argument("--min-pieces", type=int, default=26, help="Min pieces (--eval-db)")
    parser.add_argument("--max-pieces", type=int, default=32, help="Max pieces (--eval-db)")
    parser.add_argument(
        "--no-require-queens",
        action="store_true",
        help="Allow queenless positions in --eval-db mode",
    )
    parser.add_argument(
        "--min-depth", type=int, default=20, help="Min Stockfish depth (--eval-db)"
    )
    parser.add_argument(
        "--max-pv-gap",
        type=int,
        default=None,
        help="Optional max cp0 - cp1 gap when MultiPV>=2 (--eval-db)",
    )
    parser.add_argument("--prefilter", type=int, default=120, help="|source cp - 25| bound")
    parser.add_argument("--oversample", type=float, default=2.5, help="candidates per kept")
    parser.add_argument("--depth", type=int, default=18, help="Stockfish depth for re-scoring")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.eval_db is not None:
        build_from_eval_db(
            args.eval_db,
            count=args.count,
            min_abs_cp=args.min_abs_cp,
            max_abs_cp=args.max_abs_cp,
            min_pieces=args.min_pieces,
            max_pieces=args.max_pieces,
            require_queens=not args.no_require_queens,
            min_depth=args.min_depth,
            max_pv_gap=args.max_pv_gap,
            seed=args.seed,
            out=args.out,
        )
        return 0
    out = (
        args.out
        or REPO_ROOT / "data" / "books" / f"lichess-p{args.min_ply}-{args.max_ply}-{args.count}.epd"
    )

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from ..config import source_data_dir

    table = pq.read_table(
        source_data_dir() / "full.parquet", columns=["game", "ply", "pos", "cp", "is_valid"]
    )
    table = table.filter(table["is_valid"])
    parity = check_parity(table)
    print(f"parity check: {parity:.1%} of adjacent stored plies are one legal move apart")
    if not parity > 0.95:
        raise SystemExit("ply parity does not give the side to move; refusing to build")

    mask = pc.and_(
        pc.greater_equal(table["ply"], args.min_ply), pc.less_equal(table["ply"], args.max_ply)
    )
    early = table.filter(mask)
    game = early["game"].to_numpy(zero_copy_only=False)
    ply = early["ply"].to_numpy()
    pos = early["pos"].to_numpy(zero_copy_only=False)
    cp = early["cp"].to_numpy()
    white_cp = np.where(ply % 2 == 0, cp, -cp)  # stored cp is for the side to move
    keep = np.abs(white_cp - 25) <= args.prefilter
    print(f"{len(ply):,} positions at plies {args.min_ply}-{args.max_ply}, {keep.sum():,} level")

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(np.flatnonzero(keep))
    seen_games: set[str] = set()
    seen_fens: set[str] = set()
    cands: list[tuple[str, str, int]] = []
    n_cands = int(args.count * args.oversample)
    for i in idx:
        if game[i] in seen_games:
            continue
        board = board_from_stored(pos[i], int(ply[i]))
        if not board.is_valid() or board.is_game_over():
            continue
        epd = board.epd()
        if epd in seen_fens:
            continue
        seen_games.add(game[i])
        seen_fens.add(epd)
        cands.append((board.fen(), str(game[i]), int(ply[i])))
        if len(cands) >= n_cands:
            break
    print(f"{len(cands)} candidates; re-scoring at depth {args.depth} on {args.workers} workers")

    t0 = time.monotonic()
    with Pool(args.workers, initializer=_start_engine) as pool:
        scores = pool.map(_score, [(fen, args.depth) for fen, _, _ in cands], chunksize=4)
    print(f"scored in {time.monotonic() - t0:.0f}s")

    kept = [
        (fen, g, p, s)
        for (fen, g, p), s in zip(cands, scores, strict=True)
        if args.min_cp <= s <= args.max_cp
    ]
    if len(kept) < args.count:
        raise SystemExit(f"only {len(kept)} positions in range; raise --oversample")
    kept = kept[: args.count]  # candidates are already in random order
    sf = np.array([s for *_, s in kept])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write(
            f"# {args.count} positions, plies {args.min_ply}-{args.max_ply} of held-out Lichess "
            f"games ({source_data_dir().name}), Stockfish depth {args.depth} "
            f"{args.min_cp}..{args.max_cp} cp for White, seed {args.seed}\n"
        )
        for fen, g, p, s in kept:
            f.write(f'{fen} c0 "{g} ply {p} sf {s:+d}";\n')
    black = sum(chess.Board(fen).turn == chess.BLACK for fen, *_ in kept)
    print(
        f"wrote {out}: {len(kept)} positions, White POV cp mean {sf.mean():+.0f} "
        f"(5/50/95%: {np.percentile(sf, [5, 50, 95]).round().astype(int).tolist()}), "
        f"{black} with Black to move"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

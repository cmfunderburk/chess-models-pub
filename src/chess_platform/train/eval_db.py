"""Stream the Lichess Cloud Eval DB (.jsonl.zst or .jsonl) into compact 48-byte binary shards.

Each accepted position is stored as one fixed-size `RECORD_DTYPE` (48 bytes) in mover POV:
    board   uint8[32]   nibble-packed 64 squares (a1..h8, vertically mirrored for Black)
    flags   uint8       (ep_file << 4) | castling_bits
    depth   uint8       Stockfish search depth (clipped to 255)
    moves   uint16[3]   top-3 MultiPV moves in mover POV (`NO_MOVE=65535` if absent)
    cps     int16[3]    top-3 MultiPV mover-POV evals (mates as +/-(10000 - |mate|))
    reply   uint16      opponent's reply `pvs[0].line[1]` in root mover POV (or `NO_MOVE`)

Positions are filtered by `--min-depth`, strictly deduplicated against DeepMind's 10k
puzzles (including full puzzle PGNs by default), and hash-routed into `num_shards` training
shards plus a held-out `valid.bin` so every shard is an i.i.d. uniform slice.

    uv run python -m chess_platform.train.eval_db \\
        data/datasets/lichess_db_eval.jsonl.zst \\
        --out data/datasets/eval-d20 --min-depth 20 --max-positions 50000000
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import BinaryIO

import numpy as np

from ..config import DATASETS_DIR, DEFAULT_EVAL_DB, DEFAULT_PUZZLES
from ..eval.puzzles import load_puzzles, puzzle_fens
from ..nn.moves import NO_MOVE, encode_move_uci, encode_reply_uci, pack_fen

MATE_CP = 10_000
MAX_FINITE_CP = 9_000  # keeps finite centipawns strictly inside mate scores
VALID_BUCKET = 65535

RECORD_DTYPE = np.dtype(
    [
        ("board", "u1", 32),
        ("flags", "u1"),
        ("depth", "u1"),
        ("moves", "<u2", 3),
        ("cps", "<i2", 3),
        ("reply", "<u2"),
    ]
)
assert RECORD_DTYPE.itemsize == 48
_TAIL_STRUCT = struct.Struct("<BB3H3hH")
assert 32 + _TAIL_STRUCT.size == RECORD_DTYPE.itemsize


@dataclass
class BuildStats:
    lines_read: int = 0
    kept_train: int = 0
    kept_valid: int = 0
    skipped_depth: int = 0
    skipped_puzzle: int = 0
    skipped_sample: int = 0
    skipped_malformed: int = 0


def _is_valid_uci(uci: str) -> bool:
    if len(uci) not in (4, 5):
        return False
    if not (
        "a" <= uci[0] <= "h"
        and "1" <= uci[1] <= "8"
        and "a" <= uci[2] <= "h"
        and "1" <= uci[3] <= "8"
    ):
        return False
    return len(uci) == 4 or uci[4] in ("q", "r", "b", "n")


def _pv_mover_cp(pv: dict, sign: int) -> int | None:
    if "mate" in pv and pv["mate"] is not None:
        m = int(pv["mate"])
        if m == 0:
            return None
        raw = (MATE_CP - min(abs(m), 999)) * (1 if m > 0 else -1)
        return sign * raw
    if "cp" in pv and pv["cp"] is not None:
        val = sign * int(pv["cp"])
        if val > MAX_FINITE_CP:
            return MAX_FINITE_CP
        if val < -MAX_FINITE_CP:
            return -MAX_FINITE_CP
        return val
    return None


def parse_eval_line(
    line: str | bytes,
    *,
    min_depth: int = 20,
    excluded_fens: set[str] | frozenset[str] = frozenset(),
    sample_rate: float = 1.0,
    val_permille: int = 2,
    num_shards: int = 64,
) -> tuple[str, int, bytes | None]:
    """Parse one JSONL line from the Lichess Eval DB.

    Returns `(status, bucket, record_bytes)` where `status` is `"ok"` or a skip reason
    (`"depth"`, `"puzzle"`, `"sample"`, `"malformed"`). `bucket` is `0..num_shards-1`
    for train or `VALID_BUCKET` for validation.
    """
    try:
        obj = json.loads(line)
        fen = obj["fen"]
        evals = obj["evals"]
    except (ValueError, KeyError, TypeError):
        return "malformed", 0, None

    if not evals:
        return "malformed", 0, None

    # Canonical 4-field FEN (Lichess Eval DB already uses 4 fields, normalize defensively).
    parts = fen.split()
    if len(parts) < 4:
        return "malformed", 0, None
    fen4 = fen if len(parts) == 4 else f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}"

    # Pick the deepest evaluation (tie-break: more MultiPVs, then more knodes).
    best_eval = None
    best_key = (-1, -1, -1)
    for ev in evals:
        depth = ev.get("depth", 0)
        pvs = ev.get("pvs")
        if not pvs or not pvs[0].get("line"):
            continue
        key = (depth, len(pvs), ev.get("knodes", 0))
        if key > best_key:
            best_key = key
            best_eval = ev

    if best_eval is None:
        return "malformed", 0, None

    depth = int(best_eval["depth"])
    if depth < min_depth:
        return "depth", 0, None

    if excluded_fens and fen4 in excluded_fens:
        return "puzzle", 0, None

    h = zlib.crc32(fen4.encode("ascii")) & 0xFFFFFFFF
    is_valid = (h % 1000) < val_permille
    if not is_valid and sample_rate < 1.0:
        # Independent hash seed so subsampling is orthogonal to split & shard routing.
        h_sample = zlib.crc32(fen4.encode("ascii"), 0x9E3779B9) & 0xFFFFFFFF
        if (h_sample / 4294967296.0) >= sample_rate:
            return "sample", 0, None

    try:
        board_bytes, flags, black = pack_fen(fen4)
    except (KeyError, IndexError, ValueError):
        return "malformed", 0, None

    sign = -1 if black else 1
    # Lichess Eval DB encodes castling in Chess960 king-captures-rook form (e1h1/e1a1/e8h8/e8a8).
    # Normalize to standard UCI (e1g1/e1c1/e8g8/e8c8) whenever the king sits on e1/e8.
    mover_king_e1 = (board_bytes[2] & 0x0F) == 6
    opp_king_e8 = (board_bytes[30] & 0x0F) == 12

    moves = [NO_MOVE, NO_MOVE, NO_MOVE]
    cps = [0, 0, 0]
    reply = NO_MOVE
    seen_moves: set[int] = set()
    slot = 0
    for i, pv in enumerate(best_eval["pvs"]):
        if slot >= 3:
            break
        line_str = pv.get("line")
        if not line_str:
            continue
        toks = line_str.split()
        if not toks or not _is_valid_uci(toks[0]):
            continue
        cp = _pv_mover_cp(pv, sign)
        if cp is None:
            continue
        m_idx = encode_move_uci(toks[0], black)
        if mover_king_e1:
            if m_idx == 263:  # e1h1 -> e1g1 (O-O)
                m_idx = 262
            elif m_idx == 256:  # e1a1 -> e1c1 (O-O-O)
                m_idx = 258
        if m_idx in seen_moves:
            continue
        seen_moves.add(m_idx)
        moves[slot] = m_idx
        cps[slot] = cp
        if i == 0 and len(toks) >= 2 and _is_valid_uci(toks[1]):
            rep = encode_reply_uci(toks[1], black)
            if opp_king_e8:
                if rep == 3903:  # e8h8 -> e8g8 (60*64 + 63 -> 60*64 + 62)
                    rep = 3902
                elif rep == 3896:  # e8a8 -> e8c8 (60*64 + 56 -> 60*64 + 58)
                    rep = 3898
            reply = rep
        slot += 1

    if slot == 0:
        return "malformed", 0, None

    rec = board_bytes + _TAIL_STRUCT.pack(
        flags,
        min(depth, 255),
        moves[0],
        moves[1],
        moves[2],
        cps[0],
        cps[1],
        cps[2],
        reply,
    )
    bucket = VALID_BUCKET if is_valid else ((h >> 10) % num_shards)
    return "ok", bucket, rec


# Worker state for multiprocessing
_W_EXCLUDED: frozenset[str] = frozenset()
_W_CFG: tuple[int, float, int, int] = (20, 1.0, 2, 64)


def _init_worker(
    excluded: frozenset[str],
    min_depth: int,
    sample_rate: float,
    val_permille: int,
    num_shards: int,
) -> None:
    global _W_EXCLUDED, _W_CFG
    _W_EXCLUDED = excluded
    _W_CFG = (min_depth, sample_rate, val_permille, num_shards)


def _process_chunk(lines: list[bytes]) -> tuple[bytes, bytes, tuple[int, int, int, int, int, int]]:
    min_depth, sample_rate, val_permille, num_shards = _W_CFG
    excluded = _W_EXCLUDED
    buckets: list[int] = []
    recs = bytearray()
    n_depth = n_puzzle = n_sample = n_bad = 0
    for line in lines:
        status, bucket, rec = parse_eval_line(
            line,
            min_depth=min_depth,
            excluded_fens=excluded,
            sample_rate=sample_rate,
            val_permille=val_permille,
            num_shards=num_shards,
        )
        if rec is not None:
            buckets.append(bucket)
            recs.extend(rec)
        elif status == "depth":
            n_depth += 1
        elif status == "puzzle":
            n_puzzle += 1
        elif status == "sample":
            n_sample += 1
        else:
            n_bad += 1
    b_arr = np.array(buckets, dtype=np.uint16).tobytes()
    return b_arr, bytes(recs), (len(lines), len(buckets), n_depth, n_puzzle, n_sample, n_bad)


def _iter_chunks(stream: BinaryIO, chunk_size: int) -> Iterator[list[bytes]]:
    chunk: list[bytes] = []
    for line in stream:
        chunk.append(line)
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def open_eval_stream(path: Path) -> tuple[BinaryIO, subprocess.Popen | None]:
    """Open `.jsonl.zst` via `zstdcat` or plain `.jsonl` directly."""
    if path.suffix == ".zst":
        exe = shutil.which("zstdcat") or shutil.which("zstd")
        if exe is None:
            raise FileNotFoundError("need `zstdcat` or `zstd` on PATH to stream .zst files")
        cmd = [exe, str(path)] if exe.endswith("zstdcat") else [exe, "-dc", str(path)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 20)
        assert proc.stdout is not None
        return proc.stdout, proc
    return path.open("rb", buffering=1 << 20), None


def build_shards(
    source: Path,
    out_dir: Path,
    *,
    min_depth: int = 20,
    max_positions: int | None = None,
    max_valid: int = 100_000,
    sample_rate: float = 1.0,
    val_permille: int = 2,
    num_shards: int = 64,
    workers: int = 8,
    chunk_size: int = 10_000,
    excluded_fens: frozenset[str] = frozenset(),
    progress: bool = True,
) -> BuildStats:
    """Stream `source` into `num_shards` train shards + `valid.bin` inside `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale shard files if overwriting
    for old in out_dir.glob("shard-*.bin"):
        old.unlink()
    valid_path = out_dir / "valid.bin"
    if valid_path.exists():
        valid_path.unlink()

    shard_files = [
        (out_dir / f"shard-{i:05d}.bin").open("wb", buffering=1 << 18) for i in range(num_shards)
    ]
    valid_file = valid_path.open("wb", buffering=1 << 18)
    stats = BuildStats()
    t0 = time.monotonic()
    last_report = t0

    stream, proc = open_eval_stream(source)
    stopped_early = False
    try:
        chunks = _iter_chunks(stream, chunk_size)
        if workers <= 1:
            _init_worker(excluded_fens, min_depth, sample_rate, val_permille, num_shards)
            results_iter = map(_process_chunk, chunks)
            pool = None
        else:
            ctx = get_context("spawn")
            pool = ctx.Pool(
                workers,
                initializer=_init_worker,
                initargs=(excluded_fens, min_depth, sample_rate, val_permille, num_shards),
            )
            results_iter = pool.imap_unordered(_process_chunk, chunks, chunksize=1)

        try:
            for b_bytes, rec_bytes, (n_lines, _n_ok, n_d, n_p, n_s, n_bad) in results_iter:
                stats.lines_read += n_lines
                stats.skipped_depth += n_d
                stats.skipped_puzzle += n_p
                stats.skipped_sample += n_s
                stats.skipped_malformed += n_bad

                if b_bytes:
                    buckets = np.frombuffer(b_bytes, dtype=np.uint16)
                    recs = np.frombuffer(rec_bytes, dtype=RECORD_DTYPE)
                    val_mask = buckets == VALID_BUCKET
                    if val_mask.any() and stats.kept_valid < max_valid:
                        v_recs = recs[val_mask]
                        room = max_valid - stats.kept_valid
                        if len(v_recs) > room:
                            v_recs = v_recs[:room]
                        valid_file.write(v_recs.tobytes())
                        stats.kept_valid += len(v_recs)

                    tr_mask = ~val_mask
                    if tr_mask.any():
                        t_buckets = buckets[tr_mask]
                        t_recs = recs[tr_mask]
                        if max_positions is not None:
                            room = max_positions - stats.kept_train
                            if room <= 0:
                                stopped_early = True
                                break
                            if len(t_recs) > room:
                                t_buckets = t_buckets[:room]
                                t_recs = t_recs[:room]
                        # Group by shard bucket for bulk writes
                        order = np.argsort(t_buckets, kind="mergesort")
                        sb = t_buckets[order]
                        sr = t_recs[order]
                        uniq, starts, counts = np.unique(sb, return_index=True, return_counts=True)
                        for b_id, s_idx, cnt in zip(uniq, starts, counts, strict=True):
                            shard_files[int(b_id)].write(sr[s_idx : s_idx + cnt].tobytes())
                        stats.kept_train += len(t_recs)

                if max_positions is not None and stats.kept_train >= max_positions:
                    stopped_early = True
                    break

                now = time.monotonic()
                if progress and now - last_report >= 5.0:
                    elapsed = now - t0
                    rate = stats.lines_read / elapsed
                    print(
                        f"  read {stats.lines_read:>11,} ({rate / 1e3:5.1f}k/s) | "
                        f"train {stats.kept_train:>10,} | valid {stats.kept_valid:>7,} | "
                        f"excl_puzzle {stats.skipped_puzzle:,}",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_report = now
        finally:
            if pool is not None:
                pool.terminate() if stopped_early else pool.close()
                pool.join()
    finally:
        if proc is not None:
            if stopped_early:
                proc.terminate()
            try:
                stream.close()
            except OSError:
                pass
            proc.wait()
        else:
            stream.close()
        for f in shard_files:
            f.close()
        valid_file.close()

    shard_counts = [
        (out_dir / f"shard-{i:05d}.bin").stat().st_size // RECORD_DTYPE.itemsize
        for i in range(num_shards)
    ]
    meta = {
        "source": str(source),
        "record_bytes": RECORD_DTYPE.itemsize,
        "min_depth": min_depth,
        "sample_rate": sample_rate,
        "val_permille": val_permille,
        "num_shards": num_shards,
        "train_positions": stats.kept_train,
        "valid_positions": stats.kept_valid,
        "shard_counts": shard_counts,
        "excluded_fens": len(excluded_fens),
        "stats": stats.__dict__,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return stats


def open_shards(dataset_dir: Path) -> tuple[list[np.memmap], np.memmap]:
    """Memory-map `(train_shards, valid_array)` from a built eval_db directory."""
    shards = []
    for path in sorted(dataset_dir.glob("shard-*.bin")):
        n = path.stat().st_size // RECORD_DTYPE.itemsize
        if n > 0:
            shards.append(np.memmap(path, dtype=RECORD_DTYPE, mode="r", shape=(n,)))
    valid_path = dataset_dir / "valid.bin"
    n_val = valid_path.stat().st_size // RECORD_DTYPE.itemsize if valid_path.exists() else 0
    valid = (
        np.memmap(valid_path, dtype=RECORD_DTYPE, mode="r", shape=(n_val,))
        if n_val > 0
        else np.empty(0, dtype=RECORD_DTYPE)
    )
    return shards, valid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval_db",
        description="Stream Lichess Cloud Eval DB into compact 48-byte binary shards.",
    )
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=DEFAULT_EVAL_DB,
        help=f"path to lichess_db_eval.jsonl.zst (default: {DEFAULT_EVAL_DB})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DATASETS_DIR / "eval-d20",
        help="output shard directory (default: data/datasets/eval-d20)",
    )
    parser.add_argument("--min-depth", type=int, default=20, help="minimum Stockfish depth")
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="stop after collecting this many training positions (default: full file)",
    )
    parser.add_argument("--max-valid", type=int, default=100_000, help="cap validation positions")
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=1.0,
        help="fraction of eligible train positions to keep (0..1; uniform hash sample)",
    )
    parser.add_argument("--val-permille", type=int, default=2, help="validation hash share / 1000")
    parser.add_argument("--shards", type=int, default=64, help="number of hash-shuffled shards")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 8) - 4),
        help="parallel parser workers",
    )
    parser.add_argument(
        "--puzzles",
        type=Path,
        default=DEFAULT_PUZZLES,
        help="puzzles CSV whose positions/games are excluded from training",
    )
    parser.add_argument(
        "--no-exclude-pgn",
        action="store_true",
        help="only exclude puzzle solution positions, not earlier game PGN positions",
    )
    args = parser.parse_args(argv)

    if not args.source.exists():
        raise FileNotFoundError(f"Eval DB not found at {args.source}")

    excluded: frozenset[str] = frozenset()
    if args.puzzles and args.puzzles.exists():
        t_p = time.monotonic()
        puzzles = load_puzzles(args.puzzles)
        excluded = frozenset(puzzle_fens(puzzles, include_pgn=not args.no_exclude_pgn))
        print(
            f"loaded {len(excluded):,} excluded FENs from {len(puzzles):,} puzzles "
            f"({time.monotonic() - t_p:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
    else:
        print("warning: no puzzles CSV found; skipping puzzle deduplication", file=sys.stderr)

    t0 = time.monotonic()
    stats = build_shards(
        args.source,
        args.out,
        min_depth=args.min_depth,
        max_positions=args.max_positions,
        max_valid=args.max_valid,
        sample_rate=args.sample_rate,
        val_permille=args.val_permille,
        num_shards=args.shards,
        workers=args.workers,
        excluded_fens=excluded,
    )
    elapsed = time.monotonic() - t0
    size_gb = sum(p.stat().st_size for p in args.out.glob("*.bin")) / (1024**3)
    print(
        f"done in {elapsed:.1f}s: train={stats.kept_train:,}, valid={stats.kept_valid:,}, "
        f"excluded_puzzles={stats.skipped_puzzle:,}, skipped_depth={stats.skipped_depth:,}, "
        f"disk={size_gb:.2f} GB -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

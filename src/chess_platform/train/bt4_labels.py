"""Label Eval DB shards with an Lc0 teacher (BT4): top-k policy and WDL, one row per record.

For every record of a shard built by `train/eval_db.py`, this writes one row of
`LABEL_DTYPE` (38 bytes) to a sidecar file with the same name in `--out`, row-aligned with
the shard:
    moves   uint16[K]   the teacher's top-K legal moves, this repo's mover-POV move index
                        (`NO_MOVE` past the last legal move)
    probs   float16[K]  their probabilities under the teacher's policy softmax (T=1, over
                        legal moves only); the rest of the mass is on moves outside the top K
    wdl     float16[3]  the teacher's win / draw / loss for the side to move

Records are mover-POV boards without history or colour, so each is labelled as the
White-to-move board it encodes, with lc0's `fen_only` history fill. The side-to-move plane
does not matter to BT4 (94.06% vs 94.04% on the puzzles, docs/transformers.md section 11),
and the halfmove clock is 0, as the Eval DB FENs have none.

CPU workers decode records and build planes and legal-move tables; the main process runs
the net on the GPU. Each shard is written to a temporary file and renamed when complete, so
an interrupted run resumes at the first unlabelled shard.

    nice -n 15 uv run python -m chess_platform.train.bt4_labels \\
        --data data/datasets/eval-d20-full --out data/datasets/eval-d20-full-bt4 \\
        --weights data/models/BT4-1024x15x32h-swa-6147500-policytune-332.weights.npz \\
        --shards 0-9 --valid
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from collections.abc import Callable
from multiprocessing import get_context
from pathlib import Path

import chess
import numpy as np
import torch

from ..nn.lc0 import encode_planes, legal_policy_indices
from ..nn.lc0_net import load_lc0_npz, masks_to_tensor
from ..nn.moves import NO_MOVE, unpack_board
from .eval_db import RECORD_DTYPE

TOP_K = 8
LABEL_DTYPE = np.dtype([("moves", "<u2", TOP_K), ("probs", "<f2", TOP_K), ("wdl", "<f2", 3)])
assert LABEL_DTYPE.itemsize == 38
MAX_LEGAL = 256  # > 218, the most legal moves in any chess position

_PIECE_OF_CODE = [None] + [
    chess.Piece(pt, color)
    for color in (chess.WHITE, chess.BLACK)
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
]
_CASTLE_SQUARES = (chess.H1, chess.A1, chess.H8, chess.A8)  # us_K, us_Q, them_K, them_Q


def record_board(board_bytes: np.ndarray, flags: int) -> chess.Board:
    """The White-to-move board a mover-POV record encodes (halfmove clock 0)."""
    codes = unpack_board(board_bytes)
    board = chess.Board(None)
    for sq in np.flatnonzero(codes):
        board.set_piece_at(int(sq), _PIECE_OF_CODE[codes[sq]])
    board.turn = chess.WHITE
    rights = 0
    for bit, sq in enumerate(_CASTLE_SQUARES):
        if flags >> bit & 1:
            rights |= chess.BB_SQUARES[sq]
    board.castling_rights = rights
    ep_file = flags >> 4
    board.ep_square = 40 + ep_file if ep_file < 8 else None
    return board


def encode_records(records: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CPU side: (masks u64[n,112], values f32[n,112], lc0 idx i16[n,L], our idx u16[n,L]).

    L is the most legal moves of any record in the chunk; missing slots hold -1 / NO_MOVE."""
    n = len(records)
    masks = np.empty((n, 112), np.uint64)
    values = np.empty((n, 112), np.float32)
    lc0_rows, our_rows = [], []
    for i, rec in enumerate(records):
        board = record_board(rec["board"], int(rec["flags"]))
        masks[i], values[i] = encode_planes(board, fill="fen_only")
        _, lc0_idx, our_idx = legal_policy_indices(board)
        lc0_rows.append(lc0_idx)
        our_rows.append(our_idx)
    width = max(1, max(len(r) for r in lc0_rows))
    lc0 = np.full((n, width), -1, np.int16)
    ours = np.full((n, width), NO_MOVE, np.uint16)
    for i, (a, b) in enumerate(zip(lc0_rows, our_rows, strict=True)):
        lc0[i, : len(a)] = a
        ours[i, : len(b)] = b
    return masks, values, lc0, ours


def _worker_init() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.nice(10)


def _encode_chunk(args: tuple[str, int, int]) -> tuple[int, tuple]:
    path, start, stop = args
    shard = np.memmap(path, dtype=RECORD_DTYPE, mode="r")
    return start, encode_records(np.array(shard[start:stop]))


@torch.inference_mode()
def label_batch(
    model: torch.nn.Module,
    device: torch.device,
    masks: np.ndarray,
    values: np.ndarray,
    lc0: np.ndarray,
    ours: np.ndarray,
) -> np.ndarray:
    """GPU side: run the teacher and keep the top-K legal moves and the WDL."""
    m = masks_to_tensor(masks).to(device, non_blocking=True)
    v = torch.from_numpy(values).to(device, non_blocking=True)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        pol, wdl = model(m, v)
    idx = torch.from_numpy(lc0.astype(np.int64)).to(device)
    legal = idx >= 0
    logits = pol.float().gather(1, idx.clamp_min(0)).masked_fill(~legal, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    k = min(TOP_K, probs.shape[1])
    top_p, top_slot = probs.topk(k, dim=-1)
    our_moves = torch.from_numpy(ours.astype(np.int64)).to(device).gather(1, top_slot)
    our_moves = our_moves.masked_fill(top_p <= 0, NO_MOVE)  # fewer than K legal moves

    out = np.zeros(len(masks), LABEL_DTYPE)
    out["moves"][:] = NO_MOVE
    out["moves"][:, :k] = our_moves.cpu().numpy()
    out["probs"][:, :k] = top_p.cpu().numpy()
    out["wdl"] = wdl.float().cpu().numpy()
    return out


def label_file(
    src: Path,
    dst: Path,
    model: torch.nn.Module,
    device: torch.device,
    pool,
    *,
    chunk: int = 2048,
    max_rows: int | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> int:
    """Label every record of `src` into `dst` (resumable via `dst.tmp` + `dst.done`)."""
    n = src.stat().st_size // RECORD_DTYPE.itemsize
    if max_rows is not None:
        n = min(n, max_rows)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    prog = dst.with_suffix(dst.suffix + ".done")
    start_row = 0
    out = None
    if tmp.exists() and prog.exists():
        try:
            saved = int(prog.read_text().strip())
            cand = np.lib.format.open_memmap(tmp, mode="r+")
            if cand.dtype == LABEL_DTYPE and cand.shape == (n,) and 0 <= saved <= n:
                start_row = saved
                out = cand
                print(f"  {src.name}: resuming from {start_row:,}/{n:,}", flush=True)
        except Exception:
            out = None
            start_row = 0
    if out is None:
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=LABEL_DTYPE, shape=(n,))
    jobs = [(str(src), s, min(s + chunk, n)) for s in range(start_row, n, chunk)]
    t0 = time.time()
    done = start_row
    for start, enc in pool.imap(_encode_chunk, jobs):
        out[start : start + len(enc[0])] = label_batch(model, device, *enc)
        done = start + len(enc[0])
        if stop_check is not None and stop_check():
            out.flush()
            del out
            prog.write_text(f"{done}\n")
            print(
                f"  {src.name}: paused cleanly at {done:,}/{n:,} ({tmp.name})",
                flush=True,
            )
            return done
        if (done - start_row) % (chunk * 100) < chunk or done == n:
            out.flush()
            prog.write_text(f"{done}\n")
            rate = (done - start_row) / max(time.time() - t0, 1e-9)
            eta = (n - done) / max(rate, 1e-9)
            print(
                f"  {src.name}: {done:,}/{n:,}  {rate:,.0f} pos/s  eta {eta / 60:.0f} min",
                flush=True,
            )
    out.flush()
    del out
    os.replace(tmp, dst)
    prog.unlink(missing_ok=True)
    return n


JOINED_DTYPE = np.dtype(
    RECORD_DTYPE.descr + [("t_moves", "<u2", TOP_K), ("t_probs", "<f2", TOP_K), ("t_wdl", "<f2", 3)]
)


def join_labels(records: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Records with their teacher labels as extra fields `t_moves`, `t_probs`, `t_wdl`."""
    if len(records) != len(labels):
        raise ValueError(f"{len(records)} records but {len(labels)} labels")
    out = np.empty(len(records), JOINED_DTYPE)
    for name in RECORD_DTYPE.names:
        out[name] = records[name]
    out["t_moves"] = labels["moves"]
    out["t_probs"] = labels["probs"]
    out["t_wdl"] = labels["wdl"]
    return out


class LabelledShard:
    """A shard and its label file, joined on read: `np.array(shard)` gives JOINED_DTYPE rows."""

    def __init__(self, records: np.ndarray, labels: np.ndarray):
        if len(records) != len(labels):
            raise ValueError(f"{len(records)} records but {len(labels)} labels")
        self.records, self.labels = records, labels

    def __len__(self) -> int:
        return len(self.records)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        out = join_labels(self.records, self.labels)
        return out if dtype is None else out.astype(dtype)


def open_labelled(
    data_dir: Path, label_dir: Path
) -> tuple[list[LabelledShard], list[int], np.ndarray]:
    """(labelled training shards, their shard ids, joined validation array).

    Only shards with a finished label file are returned; `valid.bin` must be labelled."""
    shards, ids = [], []
    for path in sorted(data_dir.glob("shard-*.bin")):
        lab = label_dir / (path.name + ".npy")
        if not lab.exists() or path.stat().st_size == 0:
            continue
        rec = np.memmap(path, dtype=RECORD_DTYPE, mode="r")
        shards.append(LabelledShard(rec, np.load(lab, mmap_mode="r")))
        ids.append(int(path.stem.split("-")[1]))
    valid_lab = label_dir / "valid.bin.npy"
    if not valid_lab.exists():
        raise FileNotFoundError(f"{valid_lab} missing: label valid.bin first (--valid)")
    valid_rec = np.memmap(data_dir / "valid.bin", dtype=RECORD_DTYPE, mode="r")
    return shards, ids, join_labels(valid_rec, np.load(valid_lab, mmap_mode="r"))


def _parse_shards(spec: str, n_shards: int) -> list[int]:
    ids: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            ids.extend(range(int(a), int(b) + 1))
        elif part:
            ids.append(int(part))
    bad = [i for i in ids if not 0 <= i < n_shards]
    if bad:
        raise ValueError(f"shard ids out of range 0..{n_shards - 1}: {bad}")
    return ids


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, required=True, help="eval_db dataset directory")
    p.add_argument("--out", type=Path, required=True, help="label directory")
    p.add_argument("--weights", type=Path, required=True, help="lc0 net .weights.npz")
    p.add_argument("--shards", default="", help="e.g. 0-9 or 0,3,5 (default: none)")
    p.add_argument("--valid", action="store_true", help="also label valid.bin")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--chunk", type=int, default=2048, help="records per GPU batch")
    p.add_argument("--max-rows", type=int, default=None, help="label only each file's head")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    meta = json.loads((args.data / "meta.json").read_text())
    ids = _parse_shards(args.shards, meta["num_shards"])
    files = [f"shard-{i:05d}.bin" for i in ids] + (["valid.bin"] if args.valid else [])
    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "meta.json"
    out_meta = {
        "source": str(args.data.resolve()),
        "teacher": args.weights.name,
        "top_k": TOP_K,
        "label_bytes": LABEL_DTYPE.itemsize,
        "format": "npy of LABEL_DTYPE, row-aligned with the source shard",
        "files": {},
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["teacher"] != out_meta["teacher"] or old["source"] != out_meta["source"]:
            raise ValueError(f"{args.out} holds labels from another teacher or dataset")
        out_meta["files"] = old["files"]

    todo = [f for f in files if not (args.out / (f + ".npy")).exists()]
    print(f"{len(files) - len(todo)} of {len(files)} files already labelled", flush=True)
    if not todo:
        return 0

    torch.set_num_threads(1)
    device = torch.device(args.device)
    stop_requested = False

    def _request_stop(signum, _frame) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            os.write(2, f"signal {signum}: pausing after current batch\n".encode())

    old_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        old_handlers[sig] = signal.signal(sig, _request_stop)

    ctx = get_context("spawn")
    try:
        with ctx.Pool(args.workers, initializer=_worker_init) as pool:
            model = load_lc0_npz(args.weights).to(device).eval()
            if not args.no_compile and device.type == "cuda":
                model = torch.compile(model, dynamic=True)
            for f in todo:
                if stop_requested:
                    break
                t0 = time.time()
                dst = args.out / (f + ".npy")
                n = label_file(
                    args.data / f,
                    dst,
                    model,
                    device,
                    pool,
                    chunk=args.chunk,
                    max_rows=args.max_rows,
                    stop_check=lambda: stop_requested,
                )
                if not dst.exists():
                    break
                out_meta["files"][f] = n
                meta_path.write_text(json.dumps(out_meta, indent=2) + "\n")
                print(f"{f}: {n:,} rows in {(time.time() - t0) / 60:.1f} min", flush=True)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    if stop_requested:
        print("paused cleanly; re-run the same command to resume", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

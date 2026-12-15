"""DAgger data: positions a student net reaches in its own games, for teacher labelling.

Imitation training only shows the student positions from the Lichess Eval DB. In play it
reaches its own positions, and its mistakes there are what lose games. DAgger plays the
student, collects the positions where it is to move, has the teacher (BT4) label them, and
trains on them alongside the original data. Repeated rounds use the improved student.

Subcommands:

    play      play games from Eval DB start positions; write the student-to-move FENs
    build     dedupe the FENs (and drop DeepMind puzzle positions) into eval_db shards
    finalize  after `train.bt4_labels` has labelled those shards, copy the teacher's top
              move and value into the records' Stockfish fields, so the trainer needs no
              special case (moves[0] = teacher's top move, cps[0] = its value as cp)
    mix       make a dataset (and label) directory of symlinks combining Eval DB shards
              with DAgger shards, for `train_transformer --labels`

Players are engine specs. Net players (`transformer:path=...`, `lc0:path=...`) are run in
batches over many concurrent games and choose by sampling their policy: at temperature
`temp` for the first `open_plies` plies after the start, then the top move except with
probability `eps`. Any other spec (e.g. `stockfish:skill=8`) is asked `choose()`.

    uv run python -m chess_platform.train.dagger play \\
        --student data/models/ab-10l-d112.pt --opponent stockfish:skill=8 \\
        --games 2000 --workers 4 --out data/dagger/r1/sf8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import chess
import numpy as np
import torch

from .. import rules
from ..config import DEFAULT_PUZZLES
from ..engines import make_engine
from ..engines.base import Limits
from ..eval.puzzles import load_puzzles, puzzle_fens
from ..nn.lc0 import encode_planes, legal_policy_indices
from ..nn.lc0_net import load_lc0_npz, masks_to_tensor
from ..nn.moves import NO_MOVE, legal_moves_encoded, pack_board, pack_fen
from ..nn.transformer import load_checkpoint
from .bt4_labels import LABEL_DTYPE, record_board
from .data import WP_K
from .eval_db import MAX_FINITE_CP, RECORD_DTYPE

# ---- players -------------------------------------------------------------------------


@dataclass
class Sampling:
    temp: float = 1.0
    open_plies: int = 8
    eps: float = 0.05


class NetPlayer:
    """A policy net that scores many boards in one batch."""

    name = "net"

    def batch(self, boards: list[chess.Board]) -> list[tuple[list[chess.Move], np.ndarray, float]]:
        """Per board: (legal moves, their logits, expected score for the side to move)."""
        raise NotImplementedError


class TransformerPlayer(NetPlayer):
    def __init__(self, path: str, device: torch.device):
        self.model, meta = load_checkpoint(Path(path), device)
        self.model.eval()
        self.device = device
        self.name = meta.get("name", Path(path).stem)

    @torch.inference_mode()
    def batch(self, boards):
        packed = [pack_board(b) for b in boards]
        b_t = torch.from_numpy(np.stack([p[0] for p in packed])).to(self.device)
        f_t = torch.from_numpy(np.array([p[1] for p in packed], np.uint8)).to(self.device)
        on_gpu = self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=on_gpu):
            pol, val_logits = self.model(b_t, f_t)
        pol = pol.float().cpu().numpy()
        val = self.model.expected_value(val_logits).cpu().numpy()
        out = []
        for i, b in enumerate(boards):
            moves, idx = legal_moves_encoded(b)
            out.append((moves, pol[i, idx], float(val[i])))
        return out


class Lc0Player(NetPlayer):
    """An Lc0 net (BT4) with the game's real move history."""

    def __init__(self, path: str, device: torch.device):
        self.model = load_lc0_npz(path).to(device).eval()
        self.device = device
        self.name = Path(path).name.removesuffix(".weights.npz")

    @torch.inference_mode()
    def batch(self, boards):
        enc = [encode_planes(b, fill="fen_only") for b in boards]
        m = masks_to_tensor(np.stack([e[0] for e in enc])).to(self.device)
        v = torch.from_numpy(np.stack([e[1] for e in enc])).to(self.device)
        on_gpu = self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=on_gpu):
            pol, wdl = self.model(m, v)
        pol = pol.float().cpu().numpy()
        wdl = wdl.float().cpu().numpy()
        out = []
        for i, b in enumerate(boards):
            moves, lc0_idx, _ = legal_policy_indices(b)
            out.append((moves, pol[i, lc0_idx], float(wdl[i, 0] + 0.5 * wdl[i, 1])))
        return out


def make_player(spec: str, device: torch.device) -> NetPlayer | object:
    """A NetPlayer for `transformer:path=...` / `lc0:path=...`, else a registry engine."""
    name, _, rest = spec.partition(":")
    params = dict(kv.split("=", 1) for kv in rest.split(",") if kv)
    if name == "transformer":
        return TransformerPlayer(params["path"], device)
    if name == "lc0":
        return Lc0Player(params["path"], device)
    return make_engine(spec)


def pick(moves: list[chess.Move], logits: np.ndarray, ply: int, s: Sampling, rng) -> chess.Move:
    sample = ply < s.open_plies or rng.random() < s.eps
    if not sample or s.temp <= 0:
        return moves[int(np.argmax(logits))]
    z = (logits - logits.max()) / s.temp
    p = np.exp(z)
    p /= p.sum()
    return moves[int(rng.choice(len(moves), p=p))]


# ---- games ---------------------------------------------------------------------------


@dataclass(eq=False)
class Game:
    board: chess.Board
    student_white: bool
    plies: int = 0
    decided: int = 0  # consecutive student moves with a near-certain value
    result: float | None = None  # student's score once over
    abandoned: bool = False  # the opponent failed mid-game


def sample_starts(data: Path, n: int, seed: int, shard: int, max_cp: int) -> list[str]:
    """`n` random positions from an Eval DB shard with Stockfish's |eval| <= `max_cp`,
    as White-to-move FENs (mover POV)."""
    recs = np.memmap(data / f"shard-{shard:05d}.bin", dtype=RECORD_DTYPE, mode="r")
    ok = np.flatnonzero(np.abs(recs["cps"][:, 0].astype(np.int32)) <= max_cp)
    rng = np.random.default_rng(seed)
    out = []
    for r in rng.permutation(ok):
        board = record_board(recs[r]["board"], int(recs[r]["flags"]))
        if rules.outcome(board) is None and board.is_valid():
            out.append(board.fen())
            if len(out) == n:
                break
    return out


def play_games(
    student: NetPlayer,
    opponent,
    starts: list[str],
    *,
    student_s: Sampling,
    opp_s: Sampling,
    limits: Limits,
    max_plies: int,
    resign_moves: int,
    resign_value: float,
    seed: int,
    concurrency: int,
    reopen=None,
) -> tuple[list[str], list[float]]:
    """Play one game from each start (student alternately White and Black).

    Returns the FENs where the student was to move (the start positions excluded) and the
    student's score in each game. A game ends at checkmate/draw, after `max_plies`, or
    once the student's value has been beyond `resign_value` of a decided result for
    `resign_moves` of its consecutive moves (scored by that value).

    If a non-net opponent fails (e.g. a UCI engine process dies), the game is abandoned
    (its positions so far are kept, it gets no score), the position is printed, and the
    opponent is replaced by `reopen()`.
    """
    rng = np.random.default_rng(seed)
    self_play = opponent is student
    fens: list[str] = []
    results: list[float] = []
    pending = [Game(chess.Board(f), student_white=(i % 2 == 0)) for i, f in enumerate(starts)]
    active: list[Game] = []
    while pending or active:
        while pending and len(active) < concurrency:
            g = pending.pop()
            if hasattr(opponent, "new_game"):
                opponent.new_game()
            active.append(g)
        stud, other = [], []
        for g in active:
            to_move_is_student = self_play or (g.board.turn == chess.WHITE) == g.student_white
            (stud if to_move_is_student else other).append(g)
        moves: dict[int, chess.Move] = {}
        if stud:
            for g, (mv, lg, val) in zip(stud, student.batch([g.board for g in stud]), strict=True):
                if g.plies > 0:
                    fens.append(g.board.fen())
                if abs(val - 0.5) >= 0.5 - resign_value:
                    g.decided += 1
                    if g.decided >= resign_moves:
                        # The student is the side to move; in self-play the score is moot.
                        g.result = 0.5 if self_play else float(val > 0.5)
                        continue
                else:
                    g.decided = 0
                moves[id(g)] = pick(mv, lg, g.plies, student_s, rng)
        if other:
            if isinstance(opponent, NetPlayer):
                for g, (mv, lg, _) in zip(
                    other, opponent.batch([g.board for g in other]), strict=True
                ):
                    moves[id(g)] = pick(mv, lg, g.plies, opp_s, rng)
            else:
                for g in other:
                    try:
                        moves[id(g)] = opponent.choose(g.board.copy(), limits)
                    except Exception as exc:  # noqa: BLE001 - any engine failure
                        if reopen is None:
                            raise
                        print(
                            f"opponent failed ({exc!r}) at {g.board.fen()}; restarting", flush=True
                        )
                        g.abandoned = True
                        try:
                            opponent.close()
                        except Exception:  # noqa: BLE001
                            pass
                        opponent = reopen()
        still = []
        for g in active:
            if g.abandoned:
                continue
            if g.result is None:
                g.board.push(moves[id(g)])
                g.plies += 1
                outcome = rules.outcome(g.board)
                if outcome is not None:
                    if outcome.winner is None:
                        g.result = 0.5
                    else:
                        g.result = float((outcome.winner == chess.WHITE) == g.student_white)
                elif g.plies >= max_plies:
                    g.result = 0.5
            if g.result is None:
                still.append(g)
            else:
                results.append(g.result)
        active = still
    return fens, results


def _play_worker(args: dict) -> tuple[list[str], list[float]]:
    torch.set_num_threads(1)
    device = torch.device(args["device"])
    student = make_player(args["student"], device)
    self_play = args["opponent"] == "self"
    holder = {"opp": student if self_play else make_player(args["opponent"], device)}

    def reopen():
        holder["opp"] = make_player(args["opponent"], device)
        return holder["opp"]

    try:
        return play_games(
            student,
            holder["opp"],
            args["starts"],
            student_s=Sampling(**args["student_s"]),
            opp_s=Sampling(**args["opp_s"]),
            limits=Limits(movetime=args["movetime"]),
            max_plies=args["max_plies"],
            resign_moves=args["resign_moves"],
            resign_value=args["resign_value"],
            seed=args["seed"],
            concurrency=args["concurrency"],
            reopen=None if self_play else reopen,
        )
    finally:
        if hasattr(holder["opp"], "close"):
            holder["opp"].close()


def cmd_play(a: argparse.Namespace) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    starts = sample_starts(a.data, a.games, a.seed, a.start_shard, a.max_start_cp)
    device = a.device or ("cuda" if torch.cuda.is_available() and a.workers == 1 else "cpu")
    chunks = np.array_split(np.arange(len(starts)), a.workers)
    jobs = [
        {
            "student": f"transformer:path={a.student}",
            "opponent": a.opponent,
            "starts": [starts[i] for i in idx],
            "student_s": vars(Sampling(a.temp, a.open_plies, a.eps)),
            "opp_s": vars(Sampling(a.opp_temp, a.opp_open_plies, a.opp_eps)),
            "movetime": a.movetime,
            "max_plies": a.max_plies,
            "resign_moves": a.resign_moves,
            "resign_value": a.resign_value,
            "seed": a.seed * 1000 + w,
            "concurrency": a.concurrency,
            "device": device,
        }
        for w, idx in enumerate(chunks)
    ]
    t0 = time.time()
    if a.workers == 1:
        outs = [_play_worker(jobs[0])]
    else:
        with get_context("spawn").Pool(a.workers, initializer=os.nice, initargs=(0,)) as pool:
            outs = pool.map(_play_worker, jobs)
    fens = [f for o in outs for f in o[0]]
    results = [r for o in outs for r in o[1]]
    (a.out / "fens.txt").write_text("\n".join(fens) + "\n")
    score = float(np.mean(results)) if results else float("nan")
    stats = {
        "student": str(a.student),
        "opponent": a.opponent,
        "games": len(results),
        "positions": len(fens),
        "unique_positions": len({f.rsplit(" ", 2)[0] for f in fens}),
        "student_score": score,
        "elo_diff": 400 * math.log10(score / (1 - score)) if 0 < score < 1 else None,
        "minutes": (time.time() - t0) / 60,
        "args": {k: str(v) for k, v in vars(a).items() if k != "func"},
    }
    (a.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "args"}), flush=True)
    return 0


# ---- build / finalize / mix ----------------------------------------------------------


def cmd_build(a: argparse.Namespace) -> int:
    excluded = puzzle_fens(load_puzzles(a.puzzles), include_pgn=True)
    seen: set[bytes] = set()
    rows = []
    n_in = n_puzzle = 0
    for src in a.inputs:
        for line in (src / "fens.txt").read_text().splitlines():
            if not line:
                continue
            n_in += 1
            board = chess.Board(line)
            if board.epd() in excluded or board.mirror().epd() in excluded:
                n_puzzle += 1
                continue
            packed, flags, _ = pack_fen(line)
            key = packed + bytes([flags])
            if key in seen:
                continue
            seen.add(key)
            rows.append((packed, flags))
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(rows))
    rec = np.zeros(len(rows), RECORD_DTYPE)
    rec["board"] = np.frombuffer(b"".join(rows[i][0] for i in order), np.uint8).reshape(-1, 32)
    rec["flags"] = [rows[i][1] for i in order]
    rec["moves"] = NO_MOVE
    rec["reply"] = NO_MOVE
    a.out.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(len(rec) / a.shard_rows))
    for s, part in enumerate(np.array_split(rec, n_shards)):
        part.tofile(a.out / f"shard-{s:05d}.bin")
    meta = {
        "source": [str(p) for p in a.inputs],
        "record_bytes": RECORD_DTYPE.itemsize,
        "num_shards": n_shards,
        "train_positions": len(rec),
        "input_positions": n_in,
        "excluded_puzzle": n_puzzle,
        "note": "DAgger positions; moves/cps are filled from teacher labels by `finalize`",
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "source"}), flush=True)
    return 0


def expected_to_cp(e: np.ndarray) -> np.ndarray:
    """Inverse of the trainer's win-probability map, clipped inside the mate range."""
    e = np.clip(e.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.clip(np.log(e / (1 - e)) / WP_K, -MAX_FINITE_CP, MAX_FINITE_CP).round()


def cmd_finalize(a: argparse.Namespace) -> int:
    for path in sorted(a.data.glob("shard-*.bin")):
        lab = np.load(a.labels / (path.name + ".npy"), mmap_mode="r")
        assert lab.dtype == LABEL_DTYPE
        rec = np.memmap(path, dtype=RECORD_DTYPE, mode="r+")
        if len(rec) != len(lab):
            raise ValueError(f"{path}: {len(rec)} records but {len(lab)} labels")
        wdl = lab["wdl"].astype(np.float32)
        rec["moves"][:, 0] = lab["moves"][:, 0]
        rec["cps"][:, 0] = expected_to_cp(wdl[:, 0] + 0.5 * wdl[:, 1]).astype(np.int16)
        rec.flush()
        print(f"{path.name}: {len(rec):,} records finalized", flush=True)
    return 0


def cmd_mix(a: argparse.Namespace) -> int:
    """Symlink chosen Eval DB shards, then the DAgger shards, into new data/label dirs."""
    for d in (a.out_data, a.out_labels):
        d.mkdir(parents=True, exist_ok=True)
        if any(d.iterdir()):
            raise FileExistsError(f"{d} is not empty")
    srcs = [(a.base_data, a.base_labels, int(i)) for i in a.base_shards.split(",")]
    srcs += [
        (a.dagger_data, a.dagger_labels, int(p.stem.split("-")[1]))
        for p in sorted(a.dagger_data.glob("shard-*.bin"))
    ]
    for new_id, (data, labels, sid) in enumerate(srcs):
        name = f"shard-{sid:05d}.bin"
        (a.out_data / f"shard-{new_id:05d}.bin").symlink_to((data / name).resolve())
        (a.out_labels / f"shard-{new_id:05d}.bin.npy").symlink_to(
            (labels / (name + ".npy")).resolve()
        )
    (a.out_data / "valid.bin").symlink_to((a.base_data / "valid.bin").resolve())
    (a.out_labels / "valid.bin.npy").symlink_to((a.base_labels / "valid.bin.npy").resolve())
    meta = {"num_shards": len(srcs), "mixed_from": [str(s[0]) for s in srcs]}
    (a.out_data / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{len(srcs)} shards -> {a.out_data}, labels -> {a.out_labels}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dagger", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(required=True)

    pl = sub.add_parser("play", help="play games and collect student-to-move FENs")
    pl.add_argument("--student", type=Path, required=True, help="transformer checkpoint")
    pl.add_argument("--opponent", default="self", help="engine spec, or 'self'")
    pl.add_argument("--games", type=int, default=1000)
    pl.add_argument("--data", type=Path, default=Path("data/datasets/eval-d20-full"))
    pl.add_argument("--start-shard", type=int, default=127, help="Eval DB shard for starts")
    pl.add_argument("--max-start-cp", type=int, default=150, help="balanced starts only")
    pl.add_argument("--workers", type=int, default=1)
    pl.add_argument("--concurrency", type=int, default=1, help="games in flight per worker")
    pl.add_argument("--device", default=None)
    pl.add_argument("--movetime", type=float, default=0.05, help="for non-net opponents")
    pl.add_argument("--temp", type=float, default=1.0)
    pl.add_argument("--open-plies", type=int, default=4)
    pl.add_argument("--eps", type=float, default=0.05)
    pl.add_argument("--opp-temp", type=float, default=1.0)
    pl.add_argument("--opp-open-plies", type=int, default=4)
    pl.add_argument("--opp-eps", type=float, default=0.05)
    pl.add_argument("--max-plies", type=int, default=300)
    pl.add_argument("--resign-moves", type=int, default=4)
    pl.add_argument("--resign-value", type=float, default=0.03)
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--out", type=Path, required=True)
    pl.set_defaults(func=cmd_play)

    bd = sub.add_parser("build", help="dedupe FENs into eval_db shards")
    bd.add_argument("inputs", type=Path, nargs="+", help="play output directories")
    bd.add_argument("--out", type=Path, required=True)
    bd.add_argument("--shard-rows", type=int, default=2_000_000)
    bd.add_argument("--puzzles", type=Path, default=DEFAULT_PUZZLES)
    bd.add_argument("--seed", type=int, default=0)
    bd.set_defaults(func=cmd_build)

    fz = sub.add_parser("finalize", help="copy teacher labels into the records")
    fz.add_argument("--data", type=Path, required=True)
    fz.add_argument("--labels", type=Path, required=True)
    fz.set_defaults(func=cmd_finalize)

    mx = sub.add_parser("mix", help="symlink Eval DB + DAgger shards into one dataset")
    mx.add_argument("--base-data", type=Path, default=Path("data/datasets/eval-d20-full"))
    mx.add_argument("--base-labels", type=Path, default=Path("data/datasets/eval-d20-full-bt4"))
    mx.add_argument("--base-shards", default="0,1")
    mx.add_argument("--dagger-data", type=Path, required=True)
    mx.add_argument("--dagger-labels", type=Path, required=True)
    mx.add_argument("--out-data", type=Path, required=True)
    mx.add_argument("--out-labels", type=Path, required=True)
    mx.set_defaults(func=cmd_mix)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())

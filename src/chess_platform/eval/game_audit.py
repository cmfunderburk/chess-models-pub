"""Audit an engine's arena games with Stockfish: where, and how, does it lose?

    uv run python -m chess_platform.eval.game_audit runs/arena/tx-9m-teacher/games.pgn \\
        --player tx-9m-teacher --model data/models/tx-9m-teacher.pt --workers 4

Pass 1 (Stockfish, parallel): every position of every game in which a player whose spec
contains `--player` took part is evaluated at a fixed node budget. Each move gets a
mover-POV win-probability loss `wp(best) - wp(after move)` on the training scale
(`wp = sigmoid(0.00368208 * cp)`). Both sides are audited, so the opponents' error
rates serve as a reference.

Pass 2 (optional `--model`, CPU): the transformer scores the audited player's positions:
the rank and probability of the move played and of Stockfish's best move under its policy,
and its own value before and after the move. A large Stockfish loss that the model's
value head did not see ("value blind spot") points at evaluation, not just move choice.

Writes `moves.jsonl` (one row per move) and `summary.txt` to `--out`.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

from .. import rules
from ..config import stockfish_path

WP_K = 0.00368208
MATE_CP = 10_000
THRESHOLDS = (("inaccuracy", 0.05), ("mistake", 0.10), ("blunder", 0.20))


def wp(cp: float) -> float:
    return 1.0 / (1.0 + math.exp(-WP_K * cp))


def _terminal_cp(board: chess.Board) -> int | None:
    """Exact mover-POV score if the game is over, else None."""
    out = rules.outcome(board)
    if out is None:
        return None
    if out.winner is None:
        return 0
    return MATE_CP if out.winner == board.turn else -MATE_CP


def _phase(board: chess.Board) -> str:
    """Opening/middlegame/endgame by non-pawn material (Q=9, R=5, B=N=3, both sides)."""
    vals = {chess.QUEEN: 9, chess.ROOK: 5, chess.BISHOP: 3, chess.KNIGHT: 3}
    npm = sum(v * len(board.pieces(pt, c)) for pt, v in vals.items() for c in chess.COLORS)
    if board.fullmove_number <= 12 and npm >= 56:
        return "opening"
    return "endgame" if npm <= 26 else "middlegame"


def _material(board: chess.Board, color: chess.Color) -> int:
    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return sum(
        v * (len(board.pieces(pt, color)) - len(board.pieces(pt, not color)))
        for pt, v in vals.items()
    )


def _audit_game(args: tuple[int, str, dict[str, str], int]) -> list[dict]:
    """Evaluate every position of one game; returns one record per move."""
    game_idx, movetext_pgn, headers, nodes = args
    game = chess.pgn.read_game(io.StringIO(movetext_pgn))
    assert game is not None
    engine = chess.engine.SimpleEngine.popen_uci(str(stockfish_path()))
    try:
        engine.configure({"Threads": 1, "Hash": 64})
        board = game.board()
        moves = list(game.mainline_moves())

        # Evaluate every position (before each move, and the final one)
        evals: list[tuple[int, str | None]] = []
        positions = [board.copy()]
        for mv in moves:
            board.push(mv)
            positions.append(board.copy())
        for pos in positions:
            exact = _terminal_cp(pos)
            if exact is not None:
                evals.append((exact, None))
                continue
            info = engine.analyse(pos, chess.engine.Limit(nodes=nodes))
            score = info["score"].pov(pos.turn).score(mate_score=MATE_CP)
            pv = info.get("pv") or []
            evals.append((int(score), pv[0].uci() if pv else None))
    finally:
        engine.quit()

    records = []
    for ply, mv in enumerate(moves):
        pos = positions[ply]
        after = positions[ply + 1]
        cp_before, best = evals[ply]
        cp_after = -evals[ply + 1][0]
        white = pos.turn == chess.WHITE
        player = headers["White"] if white else headers["Black"]
        opponent = headers["Black"] if white else headers["White"]
        result = headers["Result"]
        score = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
        reply = evals[ply + 1][1]
        reply_mv = chess.Move.from_uci(reply) if reply else None
        records.append(
            {
                "game": game_idx,
                "ply": ply,
                "fullmove": pos.fullmove_number,
                "player": player,
                "opponent": opponent,
                "white": white,
                "game_score": score if white else 1.0 - score,
                "termination": headers.get("TerminationDetail", headers.get("Termination")),
                "fen": pos.fen(),
                "move": mv.uci(),
                "best": best,
                "cp_before": cp_before,
                "cp_after": cp_after,
                "wp_loss": max(0.0, wp(cp_before) - wp(cp_after)),
                "wp_before": wp(cp_before),
                "phase": _phase(pos),
                "pieces": len(pos.piece_map()),
                "material": _material(pos, pos.turn),
                "best_is_tactical": best is not None
                and (
                    pos.is_capture(chess.Move.from_uci(best))
                    or pos.gives_check(chess.Move.from_uci(best))
                ),
                "reply_is_tactical": reply_mv is not None
                and (after.is_capture(reply_mv) or after.gives_check(reply_mv)),
            }
        )
    return records


def iter_games(pgn_path: Path, player: str) -> Iterable[tuple[int, str, dict[str, str]]]:
    with pgn_path.open(encoding="utf-8") as f:
        idx = 0
        while (game := chess.pgn.read_game(f)) is not None:
            h = dict(game.headers)
            if player in h.get("White", "") or player in h.get("Black", ""):
                yield idx, str(game), h
            idx += 1


def add_model_scores(records: list[dict], player: str, model_path: Path, threads: int) -> None:
    """Annotate the audited player's moves with the model's policy ranks and values."""
    import torch

    from ..nn.moves import legal_moves_encoded, pack_board
    from ..nn.transformer import load_checkpoint

    torch.set_num_threads(threads)
    model, _ = load_checkpoint(model_path, "cpu")
    mine = [r for r in records if player in r["player"]]
    bs = 256
    for i in range(0, len(mine), bs):
        chunk = mine[i : i + bs]
        roots, children = [], []
        for r in chunk:
            b = chess.Board(r["fen"])
            roots.append(pack_board(b))
            b.push(chess.Move.from_uci(r["move"]))
            children.append(pack_board(b))  # terminal children are overridden below
        with torch.inference_mode():
            rb = torch.from_numpy(np.stack([p for p, _ in roots]))
            rf = torch.tensor([f for _, f in roots], dtype=torch.uint8)
            pol, val = model(rb, rf)
            root_v = model.expected_value(val).numpy()
            cb = torch.from_numpy(np.stack([p for p, _ in children]))
            cf = torch.tensor([f for _, f in children], dtype=torch.uint8)
            _, cval = model(cb, cf)
            child_v = model.expected_value(cval).numpy()
        pol = pol.float().numpy()
        for j, r in enumerate(chunk):
            b = chess.Board(r["fen"])
            moves, idx = legal_moves_encoded(b)
            logits = pol[j, idx]
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            order = np.argsort(-logits)
            rank = {moves[int(k)].uci(): n + 1 for n, k in enumerate(order)}
            pmap = {m.uci(): float(p) for m, p in zip(moves, probs, strict=True)}
            after = b.copy()
            after.push(chess.Move.from_uci(r["move"]))
            exact = _terminal_cp(after)
            r["model_rank_played"] = rank[r["move"]]
            r["model_p_played"] = pmap[r["move"]]
            r["model_rank_best"] = rank.get(r["best"]) if r["best"] else None
            r["model_p_best"] = pmap.get(r["best"]) if r["best"] else None
            r["model_wp_before"] = float(root_v[j])
            r["model_wp_after"] = 1.0 - wp(exact) if exact is not None else 1.0 - float(child_v[j])


def _piece_band(n: int) -> str:
    lo = (n - 1) // 8 * 8 + 1
    return f"{lo:>2}-{lo + 7}"


def summarize(records: list[dict], player: str) -> str:
    lines: list[str] = []

    def rate_table(rows: list[dict], key, title: str) -> None:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups[key(r)].append(r)
        lines.append(f"\n{title}")
        lines.append(
            f"  {'group':<34} {'moves':>6} {'avg loss':>9} "
            + " ".join(f"{name + '%':>12}" for name, _ in THRESHOLDS)
        )
        for g in sorted(groups):
            rs = groups[g]
            losses = np.array([r["wp_loss"] for r in rs])
            lines.append(
                f"  {g:<34} {len(rs):>6} {losses.mean():>9.4f} "
                + " ".join(f"{(losses >= t).mean():>12.2%}" for _, t in THRESHOLDS)
            )

    def short(spec: str) -> str:
        if spec.startswith("transformer:"):
            name = spec.split("path=")[1].split(",")[0].rsplit("/", 1)[-1].removesuffix(".pt")
            return name + (" top_k=3" if "top_k=3" in spec else "")
        return spec

    mine = [r for r in records if player in r["player"]]
    rate_table(records, lambda r: short(r["player"]), "Per-move error rates, all players")
    rate_table(mine, lambda r: f"{short(r['player'])} | {r['phase']}", f"{player} by phase")
    rate_table(
        mine,
        lambda r: f"{short(r['player'])} | pieces {_piece_band(r['pieces'])}",
        f"{player} by piece count",
    )
    rate_table(
        mine,
        lambda r: f"{short(r['player'])} | vs {short(r['opponent'])}",
        f"{player} by opponent",
    )

    # Decisive errors: in each game the audited player lost, its largest single loss
    lines.append(f"\nDecisive error per lost game ({player}; largest single wp loss)")
    by_game: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for r in mine:
        by_game[(r["game"], r["player"])].append(r)
    decisive = []
    for rs in by_game.values():
        if rs[0]["game_score"] == 0.0:
            decisive.append(max(rs, key=lambda r: r["wp_loss"]))
    if decisive:
        n = len(decisive)

        def frac(pred) -> str:
            k = sum(1 for r in decisive if pred(r))
            return f"{k:>4} / {n} ({k / n:5.1%})"

        lines.append(f"  lost games:                         {n}")
        lines.append(f"  biggest loss >= 0.20 (a blunder):   {frac(lambda r: r['wp_loss'] >= 0.2)}")
        lines.append(f"  no blunder (gradual loss):          {frac(lambda r: r['wp_loss'] < 0.2)}")
        lines.append(
            f"  from equal-ish (wp 0.35-0.65):      "
            f"{frac(lambda r: 0.35 <= r['wp_before'] <= 0.65)}"
        )
        lines.append(
            f"  from already worse (wp < 0.35):     {frac(lambda r: r['wp_before'] < 0.35)}"
        )
        lines.append(
            f"  from better (wp > 0.65):            {frac(lambda r: r['wp_before'] > 0.65)}"
        )
        for ph in ("opening", "middlegame", "endgame"):
            lines.append(
                f"  in {ph:<11}                     {frac(lambda r, p=ph: r['phase'] == p)}"
            )
        lines.append(
            f"  opponent's reply is capture/check:  {frac(lambda r: r['reply_is_tactical'])}"
        )
        lines.append(
            f"  SF best was capture/check:          {frac(lambda r: r['best_is_tactical'])}"
        )
        lines.append(
            "  median move number:                 "
            f"{int(np.median([r['fullmove'] for r in decisive]))}"
        )

    # Model diagnosis on the audited player's errors
    scored = [r for r in mine if "model_rank_best" in r]
    if scored:
        lines.append(f"\nModel view of {player}'s errors (policy rank of SF best; value head)")
        for name, t in THRESHOLDS:
            errs = [r for r in scored if r["wp_loss"] >= t and r["model_rank_best"] is not None]
            if not errs:
                continue
            ranks = np.array([r["model_rank_best"] for r in errs])
            blind = [r for r in errs if r["model_wp_after"] >= r["model_wp_before"] - 0.05]
            m_drop = np.array([r["model_wp_before"] - r["model_wp_after"] for r in errs])
            sf_drop = np.array([r["wp_loss"] for r in errs])
            lines.append(
                f"  >= {name:<10} n={len(errs):>4}"
                f"  SF best is policy #2: {(ranks == 2).mean():5.1%}"
                f"  #3: {(ranks == 3).mean():5.1%}  #4+: {(ranks >= 4).mean():5.1%}"
                f"  median rank {int(np.median(ranks))}"
            )
            lines.append(
                f"  {'':<14} value blind spot (model saw <0.05 drop): "
                f"{len(blind) / len(errs):5.1%}   mean drop model {m_drop.mean():.3f} "
                f"vs SF {sf_drop.mean():.3f}"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="game_audit", description=__doc__.split("\n")[0])
    ap.add_argument("pgn", type=Path)
    ap.add_argument("--player", required=True, help="substring of the audited player's spec")
    ap.add_argument("--model", type=Path, default=None, help="transformer checkpoint to probe")
    ap.add_argument("--nodes", type=int, default=400_000, help="Stockfish nodes per position")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="audit only the first N games")
    args = ap.parse_args(argv)

    out = args.out or Path("runs/audit") / args.player
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, txt, h, args.nodes) for i, txt, h in iter_games(args.pgn, args.player)]
    jobs = jobs[: args.limit] if args.limit else jobs
    print(f"auditing {len(jobs)} games with {args.workers} workers", flush=True)

    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, recs in enumerate(pool.map(_audit_game, jobs, chunksize=1), 1):
            records.extend(recs)
            if n % 20 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} games, {len(records)} moves", flush=True)

    if args.model is not None:
        add_model_scores(records, args.player, args.model, threads=args.workers)

    with (out / "moves.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    text = summarize(records, args.player)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())

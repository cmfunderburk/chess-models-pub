"""chess-uci: expose any `ChessTransformer` checkpoint as a standard UCI engine.

Works directly with CuteChess, En Croissant, BanksiaGUI, Arena, and lichess-bot:

    uv run chess-uci --model lp-8x4r --device cpu
    uv run chess-uci --model data/models/lp-8x4r.pt --top-k 3 --avoid-repetition

Supported UCI options (`setoption name <Name> value <Value>`):
    TopK             int     0 = pure single-pass policy; >1 = 1-ply value rerank of top-K moves
    Loops            int     0 = checkpoint default; >0 = override recurrent loop count
    QBlend           number  weight of the Q head in the policy (only offered by nets with one)
    AvoidRepetition  bool    don't repeat positions when winning; needs `position ... moves ...`
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import TextIO

import chess

from .config import resolve_model_path
from .engines.base import Limits
from .engines.transformer_bot import TransformerBot
from .train.data import WP_K


def _wp_to_cp(wp: float) -> int:
    p = min(max(wp, 1e-4), 1.0 - 1e-4)
    return int(round(math.log(p / (1.0 - p)) / WP_K))


class UciServer:
    """Line-oriented UCI protocol loop wrapping a `TransformerBot`."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "auto",
        top_k: int = 0,
        loops: int | None = None,
        q_blend: float = 0.0,
        avoid_repetition: bool = False,
        bf16: bool = True,
        out: TextIO | None = None,
    ) -> None:
        self.checkpoint = resolve_model_path(checkpoint)
        self.device = device
        self.top_k = top_k
        self.loops = loops
        self.bf16 = bf16
        self.out = out or sys.stdout
        self.bot = TransformerBot(
            self.checkpoint,
            device=self.device,
            top_k=self.top_k,
            loops=self.loops,
            q_blend=q_blend,
            avoid_repetition=avoid_repetition,
            bf16=self.bf16,
        )
        self.board = chess.Board()

    def _send(self, line: str) -> None:
        self.out.write(line + "\n")
        self.out.flush()

    def _handle_position(self, tokens: list[str]) -> None:
        if not tokens:
            return
        if tokens[0] == "startpos":
            self.board = chess.Board()
            idx = 1
        elif tokens[0] == "fen":
            try:
                moves_idx = tokens.index("moves")
            except ValueError:
                moves_idx = len(tokens)
            fen = " ".join(tokens[1:moves_idx])
            self.board = chess.Board(fen)
            idx = moves_idx
        else:
            return

        if idx < len(tokens) and tokens[idx] == "moves":
            for uci_move in tokens[idx + 1 :]:
                mv = chess.Move.from_uci(uci_move)
                if self.board.is_legal(mv):
                    self.board.push(mv)

    def _handle_setoption(self, tokens: list[str]) -> None:
        # Format: setoption name <name...> [value <value...>]
        if "name" not in tokens:
            return
        ni = tokens.index("name") + 1
        if "value" in tokens[ni:]:
            vi = tokens.index("value", ni)
            opt_name = " ".join(tokens[ni:vi]).strip().lower()
            opt_val = " ".join(tokens[vi + 1 :]).strip()
        else:
            opt_name = " ".join(tokens[ni:]).strip().lower()
            opt_val = ""

        if opt_name == "topk":
            self.top_k = max(0, int(opt_val))
            self.bot.top_k = self.top_k
        elif opt_name == "loops":
            val = int(opt_val)
            self.loops = None if val <= 0 else val
            self.bot.loops = self.loops
        elif opt_name == "qblend" and self.bot.model.cfg.use_q_head:
            self.bot.q_blend = float(opt_val)
        elif opt_name == "avoidrepetition":
            self.bot.avoid_repetition = opt_val.lower() == "true"

    def _handle_go(self) -> None:
        if self.board.is_game_over():
            self._send("bestmove 0000")
            return
        t0 = time.perf_counter()
        _, _, root_wp = self.bot.policy_scores(self.board)
        move = self.bot.choose(self.board, Limits())
        elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
        cp = _wp_to_cp(root_wp)
        nodes = (
            1
            if self.bot.top_k <= 1
            else 1 + min(self.bot.top_k, self.board.legal_moves.count())
        )
        self._send(
            f"info depth 1 nodes {nodes} time {elapsed_ms} score cp {cp} pv {move.uci()}"
        )
        self._send(f"bestmove {move.uci()}")

    def handle_line(self, raw_line: str) -> bool:
        """Process one UCI command. Returns False when the loop should exit."""
        line = raw_line.strip()
        if not line:
            return True
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            self._send(f"id name {self.bot.name}")
            self._send("id author Chris Funderburk")
            self._send(f"option name TopK type spin default {self.top_k} min 0 max 32")
            self._send(f"option name Loops type spin default {self.loops or 0} min 0 max 16")
            if self.bot.model.cfg.use_q_head:
                self._send(f"option name QBlend type string default {self.bot.q_blend:g}")
            avoid = str(self.bot.avoid_repetition).lower()
            self._send(f"option name AvoidRepetition type check default {avoid}")
            self._send("uciok")
        elif cmd == "isready":
            self._send("readyok")
        elif cmd == "ucinewgame":
            self.board = chess.Board()
            self.bot.new_game()
        elif cmd == "position":
            self._handle_position(tokens[1:])
        elif cmd == "setoption":
            self._handle_setoption(tokens[1:])
        elif cmd == "go":
            self._handle_go()
        elif cmd == "stop":
            pass  # searchless: moves finish synchronously
        elif cmd == "quit":
            self.bot.close()
            return False
        return True

    def run(self, inp: TextIO | None = None) -> None:
        stream = inp or sys.stdin
        for line in stream:
            if not self.handle_line(line):
                break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chess-uci",
        description="Run a searchless ChessTransformer checkpoint as a UCI chess engine.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to a .pt checkpoint or a model ID in data/models/ (e.g. lp-8x4r)",
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps, or auto (default: cpu)")
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="0 = single-pass policy (default); >1 = 1-ply value rerank of top-K moves",
    )
    parser.add_argument(
        "--loops",
        type=int,
        default=None,
        help="Optional override for recurrent loop count",
    )
    parser.add_argument(
        "--q-blend",
        type=float,
        default=0.0,
        help="Weight of the Q head in the policy, for nets that have one (e.g. 0.15)",
    )
    parser.add_argument(
        "--avoid-repetition",
        action="store_true",
        help="Don't repeat positions when winning (the net alone cannot see the game's history)",
    )
    parser.add_argument("--no-bf16", action="store_true", help="Disable CUDA bf16 autocast")
    args = parser.parse_args(argv)

    server = UciServer(
        args.model,
        device=args.device,
        top_k=args.top_k,
        loops=args.loops,
        q_blend=args.q_blend,
        avoid_repetition=args.avoid_repetition,
        bf16=not args.no_bf16,
    )
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Searchless single-pass Policy + Value Transformer engine.

Default mode (`top_k=0`): encodes the root board once, runs a single forward pass of
`ChessTransformer`, masks illegal moves, and plays the highest-logit legal move.

Optional `top_k > 1`: takes the top-k policy candidates, pushes each move, and scores the
resulting child positions in one small batched forward pass using the model's value head
(with exact mate/draw adjudication via `rules.outcome`).
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import torch

from .. import rules
from ..nn.moves import legal_moves_encoded, pack_board
from ..nn.transformer import count_params, load_checkpoint
from .base import BaseEngine, Limits, pick_device


class TransformerBot(BaseEngine):
    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "auto",
        top_k: int = 0,
        loops: int | None = None,
        bf16: bool = True,
        name: str | None = None,
    ):
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if loops is not None and loops < 1:
            raise ValueError(f"loops must be >= 1, got {loops}")
        self.device = pick_device(device)
        self.model, self.meta = load_checkpoint(Path(checkpoint), self.device)
        self.top_k = top_k
        self.loops = loops
        self.use_bf16 = bf16 and self.device.type == "cuda"
        self.params = count_params(self.model, inference_only=True)
        label = self.meta.get("name", Path(checkpoint).stem)
        tags = []
        if top_k > 1:
            tags.append(f"top_k={top_k}")
        if loops is not None:
            tags.append(f"loops={loops}")
        self.name = name or f"Transformer {label}" + (f" ({', '.join(tags)})" if tags else "")

    @torch.inference_mode()
    def _forward(
        self, boards_u8: np.ndarray, flags_u8: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        b_t = torch.from_numpy(np.ascontiguousarray(boards_u8)).to(self.device)
        f_t = torch.from_numpy(np.ascontiguousarray(flags_u8)).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            pol_logits, val_logits = self.model(b_t, f_t, loops=self.loops)
        val = self.model.expected_value(val_logits).cpu().numpy()
        return pol_logits.float().cpu().numpy(), val

    def evaluate(self, board: chess.Board) -> float:
        """Expected score in [0, 1] for the side to move, exact on terminal boards."""
        outcome = rules.outcome(board)
        if outcome is not None:
            return 0.5 if outcome.winner is None else float(outcome.winner == board.turn)
        packed, flags = pack_board(board)
        _, val = self._forward(packed[None], np.array([flags], dtype=np.uint8))
        return float(val[0])

    def policy_scores(self, board: chess.Board) -> tuple[list[chess.Move], np.ndarray, float]:
        """Return `(legal_moves, legal_move_logits, root_win_prob)` from one forward pass."""
        packed, flags = pack_board(board)
        pol_logits, val = self._forward(packed[None], np.array([flags], dtype=np.uint8))
        moves, indices = legal_moves_encoded(board)
        return moves, pol_logits[0, indices], float(val[0])

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move:
        moves, logits, _ = self.policy_scores(board)
        if self.top_k <= 1 or len(moves) == 1:
            return moves[int(np.argmax(logits))]

        # Optional tiny top-k 1-ply value rerank over the top policy candidates
        k = min(self.top_k, len(moves))
        top_idx = np.argpartition(logits, -k)[-k:]
        top_idx = top_idx[np.argsort(logits[top_idx])[::-1]]

        cand_moves = [moves[int(i)] for i in top_idx]
        scores = np.empty(k, dtype=np.float64)
        live_pos: list[int] = []
        live_boards: list[np.ndarray] = []
        live_flags: list[int] = []

        for slot, mv in enumerate(cand_moves):
            board.push(mv)
            outcome = rules.outcome(board)
            if outcome is not None:
                # Opponent's expected score: 0.0 if we mated, 0.5 if draw
                scores[slot] = 0.5 if outcome.winner is None else 0.0
            else:
                packed, flags = pack_board(board)
                live_pos.append(slot)
                live_boards.append(packed)
                live_flags.append(flags)
            board.pop()

        if live_pos:
            _, opp_vals = self._forward(
                np.stack(live_boards, axis=0),
                np.array(live_flags, dtype=np.uint8),
            )
            for slot, v in zip(live_pos, opp_vals, strict=True):
                scores[slot] = float(np.clip(v, 1e-6, 1.0 - 1e-6))

        return cand_moves[int(np.argmin(scores))]

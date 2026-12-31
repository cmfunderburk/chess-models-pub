"""Searchless single-pass Policy + Value Transformer engine.

Default mode (`top_k=0`): encodes the root board once, runs a single forward pass of
`ChessTransformer`, masks illegal moves, and plays the highest-logit legal move.

Optional `top_k > 1`: takes the top-k policy candidates, pushes each move, and scores the
resulting child positions in one small batched forward pass using the model's value head
(with exact mate/draw adjudication via `rules.outcome`).

Optional `avoid_repetition`: the net sees one position and no game history, so without help it
shuffles in won positions until the third repetition. With this set, a move that returns to an
earlier position of the game counts as a draw. So does one that lets the opponent complete a
third repetition, when the root value is above `REPETITION_MIN_VALUE`:

- single pass: when the root value is above `REPETITION_MIN_VALUE`, play the best policy move
  that does not repeat;
- `top_k > 1`: repeating candidates score exactly 0.5, and are reranked against the `top_k`
  best moves that do not repeat (so the number of child evaluations stays at most `top_k`).

It is off by default so that existing arena specs keep meaning what they meant when their games
were played. It does not apply to PUCT search.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import chess
import numpy as np
import torch

from .. import rules
from ..nn.moves import legal_moves_encoded, pack_board
from ..nn.transformer import count_params, load_checkpoint
from .base import BaseEngine, Limits, pick_device

REPETITION_MIN_VALUE = 0.6  # single pass: a draw is worth avoiding above this (as in PawnBot)


def blend_q_logits(
    pol_legal: np.ndarray,
    q_legal: np.ndarray,
    q_blend: float,
    q_top_k: int = 0,
) -> np.ndarray:
    """Blend 0-ply `Q(s, a)` logits into legal-move policy logits.

    When `q_top_k > 0`, only the top-`q_top_k` moves by raw policy logit receive the
    `q_blend * q_legal` adjustment, and all tail moves are kept strictly below the
    minimum blended score of the top-`q_top_k` set so unsupervised OOD `Q` logits on
    low-policy blunder moves cannot leak into the top candidates.
    """
    pol = np.asarray(pol_legal, dtype=np.float32)
    if q_blend == 0.0 or len(pol) == 0:
        return pol.copy()
    q = np.asarray(q_legal, dtype=np.float32)
    if q_top_k <= 0 or q_top_k >= len(pol):
        return pol + np.float32(q_blend) * q
    k = min(q_top_k, len(pol))
    top_idx = np.argpartition(pol, -k)[-k:]
    out = pol.copy()
    top_blended = pol[top_idx] + np.float32(q_blend) * q[top_idx]
    out[top_idx] = top_blended
    # Shift tail strictly below min(top_blended) while preserving tail order
    tail_mask = np.ones(len(pol), dtype=bool)
    tail_mask[top_idx] = False
    if tail_mask.any():
        floor = float(top_blended.min()) - 1.0
        tail_max = float(pol[tail_mask].max())
        if tail_max >= floor:
            out[tail_mask] = pol[tail_mask] - np.float32(tail_max - floor)
    return out


def _repeating_moves(board: chess.Board, moves: list[chess.Move], ahead: bool) -> np.ndarray:
    """Mask of moves that steer towards a repetition draw (needs the game's move stack).

    Always: moves that return to a position already seen in this game. When `ahead`, also moves
    that let the opponent reply with a third repetition. An opponent who is winning would not
    take that draw, so it only counts when we are the side avoiding it.
    """
    out = np.zeros(len(moves), dtype=bool)
    past = board.copy()
    seen = Counter([past._transposition_key()])
    while past.halfmove_clock and past.move_stack:  # nothing before a capture or pawn move
        past.pop()
        seen[past._transposition_key()] += 1
    twice = {key for key, n in seen.items() if n >= 2} if ahead else set()
    for i, mv in enumerate(moves):
        board.push(mv)
        out[i] = board._transposition_key() in seen
        if twice and not out[i]:
            for reply in board.legal_moves:
                board.push(reply)
                out[i] = board._transposition_key() in twice
                board.pop()
                if out[i]:
                    break
        board.pop()
    return out


class TransformerBot(BaseEngine):
    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "auto",
        top_k: int = 0,
        loops: int | None = None,
        bf16: bool = True,
        q_blend: float = 0.0,
        q_top_k: int = 0,
        gate: float = 0.0,
        beta: float = 0.0,
        nodes: int = 0,
        c_puct: float = 1.75,
        policy_temp: float = 1.4,
        fpu_reduction: float = 0.05,
        batch_leaves: int = 0,
        puct_time: float = 0.0,
        compile_net: bool = False,
        int8_cpu: bool = False,
        avoid_repetition: bool = False,
        name: str | None = None,
    ):
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if loops is not None and loops < 1:
            raise ValueError(f"loops must be >= 1, got {loops}")
        if q_top_k < 0:
            raise ValueError(f"q_top_k must be >= 0, got {q_top_k}")
        if gate < 0.0:
            raise ValueError(f"gate must be >= 0, got {gate}")
        if nodes < 0:
            raise ValueError(f"nodes must be >= 0, got {nodes}")
        if batch_leaves < 0:
            raise ValueError(f"batch_leaves must be >= 0, got {batch_leaves}")
        if puct_time < 0.0:
            raise ValueError(f"puct_time must be >= 0, got {puct_time}")
        if avoid_repetition and (nodes > 1 or puct_time > 0.0):
            raise ValueError("avoid_repetition is not implemented for PUCT search")
        self.device = pick_device(device)
        self.model, self.meta = load_checkpoint(Path(checkpoint), self.device)
        self.params = count_params(self.model, inference_only=True)
        if int8_cpu and self.device.type == "cpu":
            from ..nn.quant import accelerate_cpu_int8

            self.model = accelerate_cpu_int8(self.model)
        if q_blend != 0.0 and not self.model.cfg.use_q_head:
            raise ValueError(f"q_blend={q_blend} requested but checkpoint has use_q_head=False")
        self.exec_model = (
            torch.compile(self.model, mode="reduce-overhead")
            if compile_net and self.device.type == "cuda"
            else self.model
        )
        self.top_k = top_k
        self.loops = loops
        self.q_blend = q_blend
        self.q_top_k = q_top_k
        self.gate = gate
        self.beta = beta
        self.nodes = nodes
        self.c_puct = c_puct
        self.policy_temp = policy_temp
        self.fpu_reduction = fpu_reduction
        self.batch_leaves = batch_leaves
        self.puct_time = puct_time
        self.compile_net = compile_net and self.device.type == "cuda"
        self.int8_cpu = int8_cpu and self.device.type == "cpu"
        self.avoid_repetition = avoid_repetition
        self.use_bf16 = bf16 and self.device.type == "cuda"
        label = self.meta.get("name", Path(checkpoint).stem)
        tags = []
        if puct_time > 0.0:
            tags.append(f"puct={puct_time:g}s")
        elif nodes > 1:
            tags.append(f"nodes={nodes}")
        elif top_k > 1:
            tags.append(f"top_k={top_k}")
        if loops is not None:
            tags.append(f"loops={loops}")
        if q_blend != 0.0:
            tags.append(f"q_blend={q_blend:g}")
            if q_top_k > 0:
                tags.append(f"q_top_k={q_top_k}")
        if gate > 0.0:
            tags.append(f"gate={gate:g}")
        if beta != 0.0:
            tags.append(f"beta={beta:g}")
        if avoid_repetition:
            tags.append("avoid repetition")
        if self.int8_cpu:
            tags.append("int8")
        self.name = name or f"Transformer {label}" + (f" ({', '.join(tags)})" if tags else "")

    @torch.inference_mode()
    def _forward(
        self,
        boards_u8: np.ndarray,
        flags_u8: np.ndarray,
        *,
        warped_val: bool = False,
        with_q: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        b_t = torch.from_numpy(np.ascontiguousarray(boards_u8)).to(self.device)
        f_t = torch.from_numpy(np.ascontiguousarray(flags_u8)).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            if with_q:
                pol_logits, val_logits, aux = self.model(
                    b_t, f_t, return_aux=True, loops=self.loops
                )
                q_logits = aux["q"].float()
            else:
                pol_logits, val_logits = self.model(b_t, f_t, loops=self.loops)
                q_logits = None
        val_t = (
            self.model.expected_score_warped(val_logits)
            if warped_val
            else self.model.expected_value(val_logits)
        )
        if q_logits is not None:
            return pol_logits.float().cpu().numpy(), val_t.cpu().numpy(), q_logits.cpu().numpy()
        return pol_logits.float().cpu().numpy(), val_t.cpu().numpy()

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
        moves, indices = legal_moves_encoded(board)
        if self.q_blend != 0.0:
            pol_logits, val, q_logits = self._forward(
                packed[None], np.array([flags], dtype=np.uint8), with_q=True
            )
            blended = blend_q_logits(
                pol_logits[0, indices], q_logits[0, indices], self.q_blend, self.q_top_k
            )
            return moves, blended, float(val[0])
        pol_logits, val = self._forward(packed[None], np.array([flags], dtype=np.uint8))
        return moves, pol_logits[0, indices], float(val[0])

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move:
        if self.nodes > 1 or self.puct_time > 0.0:
            from .puct import batched_puct_search

            bl = (
                self.batch_leaves
                if self.batch_leaves > 0
                else (4 if self.puct_time > 0.0 else 1)
            )
            res = batched_puct_search(
                [board],
                self.exec_model,
                self.device,
                nodes=self.nodes if self.nodes > 1 else 0,
                c_puct=self.c_puct,
                fpu_reduction=self.fpu_reduction,
                policy_temp=self.policy_temp,
                q_blend=self.q_blend,
                q_top_k=self.q_top_k,
                loops=self.loops,
                bf16=self.use_bf16,
                batch_leaves_per_tree=bl,
                time_limit_s=self.puct_time if self.puct_time > 0.0 else None,
                pad_batch=bl if self.compile_net else 0,
            )[0]
            return res.best_move

        moves, logits, root_val = self.policy_scores(board)
        if len(moves) == 1:
            return moves[0]
        repeats = (
            _repeating_moves(board, moves, ahead=root_val > REPETITION_MIN_VALUE)
            if self.avoid_repetition
            else np.zeros(len(moves), dtype=bool)
        )
        if self.top_k <= 1:
            if root_val > REPETITION_MIN_VALUE and repeats.any() and not repeats.all():
                logits = np.where(repeats, -np.inf, logits)
            return moves[int(np.argmax(logits))]

        # Optional tiny top-k 1-ply value rerank over the top policy candidates
        k = min(self.top_k, len(moves))
        if repeats.any():
            # Repeating moves need no evaluation, so they don't use up the k candidates: keep
            # the k best other moves, plus any repeating move the policy ranks above the last.
            order = np.argsort(-logits, kind="stable")
            fresh_rank = np.cumsum(~repeats[order])
            n_fresh = min(k, int(fresh_rank[-1]))
            k = int(np.searchsorted(fresh_rank, n_fresh)) + 1 if n_fresh else k
            top_idx = order[:k]
        else:
            top_idx = np.argpartition(logits, -k)[-k:]
            top_idx = top_idx[np.argsort(logits[top_idx])[::-1]]

        # Margin-gated dynamic top_k: skip child pass when top-1 policy margin >= gate
        if (
            self.gate > 0.0
            and k > 1
            and not repeats[top_idx[0]]
            and (float(logits[top_idx[0]]) - float(logits[top_idx[1]])) >= self.gate
        ):
            return moves[int(top_idx[0])]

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
            elif repeats[top_idx[slot]]:
                scores[slot] = 0.5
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
                warped_val=True,
            )
            for slot, v in zip(live_pos, opp_vals, strict=True):
                scores[slot] = float(np.clip(v, 1e-6, 1.0 - 1e-6))

        if self.beta != 0.0:
            # Policy-blended rerank: minimize opp_score - beta * log_p(move)
            max_l = float(np.max(logits))
            lse = max_l + float(np.log(np.sum(np.exp(logits - max_l))))
            cand_logp = logits[top_idx] - lse
            scores = scores - self.beta * cand_logp

        return cand_moves[int(np.argmin(scores))]

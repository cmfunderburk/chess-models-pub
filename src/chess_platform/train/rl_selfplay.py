"""Outcome-based RL (PPO + GAE) via GPU-batched self-play and opponent-league games.

Starts from a pretrained `ChessTransformer` checkpoint and optimizes directly for chess
game outcomes (win = 1, draw = 0.5, loss = 0) using:
- Fast single-process GPU-batched rollouts over paired color-swapped balanced Eval-DB
  starting positions (`|cp| <= max_cp`, strictly puzzle+PGN deduplicated via Eval-DB).
- Low-temperature uncertainty-gated exploration (`--temp 0.45`, deterministic on obvious
  moves, exploratory on close multi-candidate decisions).
- Centered-value GAE(lambda) in [-1, +1] score space so discount `gamma <= 1` is symmetric
  around draws (0), pinpointing individual blunder moves while propagating terminal wins.
- Exact legal-move PPO clipped surrogate + exact analytical legal-move KL penalty against
  the frozen pretrained reference policy (`--kl-coef`) + HL-Gauss value loss + optional
  Eval-DB/BT4 supervised anchor batches (`--anchor-coef`).
- Weighted opponent pool (`--opponents self:0.5,ref:0.25,snapshots:0.25` or any `.pt`
  checkpoint path) and a fast 200-game greedy H2H evaluation vs. `ref` built into the loop.

Example:
    uv run python -m chess_platform.train.rl_selfplay rl-ab8h-sp \\
        --init data/models/ab-8h-muon.pt \\
        --data data/datasets/eval-d20-full \\
        --opponents self:0.5,ref:0.25,snapshots:0.25 \\
        --iters 100 --games-per-iter 512 --temp 0.45 --lr 2e-5 --kl-coef 0.05
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .. import rules
from ..config import DATASETS_DIR, DEFAULT_PUZZLES, MODELS_DIR, REPO_ROOT
from ..eval.puzzles import load_puzzles
from ..nn.moves import NO_MOVE, legal_moves_encoded, pack_board
from ..nn.transformer import (
    ChessTransformer,
    count_params,
    hl_gauss_target,
    load_checkpoint,
    save_checkpoint,
)
from .bt4_labels import open_labelled, record_board
from .eval_db import RECORD_DTYPE, open_shards
from .train_transformer import (
    _teacher_tensors,
    _to_tensors,
    build_optimizers,
    compute_losses,
    iter_shard_batches,
)

WP_K = 0.00368208

# ---- data structures -----------------------------------------------------------------


@dataclass
class StepRecord:
    """One student move along a trajectory (mover POV)."""

    board: np.ndarray  # uint8[32]
    flags: int
    legal_idx: np.ndarray  # int64[L] legal move indices in 0..4167
    action_slot: int  # index into legal_idx (0..L-1)
    old_logp: float  # log pi_old(a | s) at rollout temperature over legal moves
    value: float  # V(s) in [0, 1] mover POV at rollout time
    # Optional 1-ply MPO Expert Iteration candidate data (populated when exiter_k >= 2)
    old_legal_logits: np.ndarray | None = None  # float32[L] policy logits at T=1.0
    cand_slots: np.ndarray | None = None  # int32[k] top-K legal move slots
    cand_term_q: np.ndarray | None = None  # float32[k], NaN if non-terminal else mover-POV outcome
    cand_boards: list[np.ndarray] | None = None  # packed uint8[32] for non-terminal candidates
    cand_flags: list[int] | None = None  # packed flags for non-terminal candidates
    # Optional multi-ply GPU-batched PUCT Expert Iteration target distribution
    puct_target: np.ndarray | None = None  # float32[L] normalized PUCT visit distribution
    puct_flipped: bool = False
    puct_dq: float = 0.0


@dataclass
class RolloutBatch:
    """Flattened training batch collected from one iteration of games."""

    board: torch.Tensor  # uint8[N, 32]
    flags: torch.Tensor  # uint8[N]
    legal_idx: torch.Tensor  # int64[N, M] padded legal move indices
    legal_mask: torch.Tensor  # bool[N, M]
    action_slot: torch.Tensor  # int64[N]
    old_logp: torch.Tensor  # float32[N]
    advantages: torch.Tensor  # float32[N] (unnormalized GAE advantages in [-2, 2] scale)
    value_targets: torch.Tensor  # float32[N] in [0, 1]
    stats: dict[str, float] = field(default_factory=dict)
    # Optional target distributions over legal_idx for future search-assisted Expert Iteration
    target_probs: torch.Tensor | None = None


@dataclass
class OpponentEntry:
    name: str
    weight: float
    kind: str  # "self", "ref", "snapshots", "model"
    path: Path | None = None
    model: ChessTransformer | None = None


# ---- GAE & legal-move probability math -----------------------------------------------


def compute_gae(
    values_wp: list[float] | np.ndarray,
    *,
    outcome_wp: float,
    terminated: bool,
    bootstrap_wp: float = 0.5,
    gamma: float = 0.995,
    lam: float = 0.92,
) -> tuple[np.ndarray, np.ndarray]:
    """Centered-score GAE(lambda) for one player's trajectory.

    Works in centered score space `u = 2 * wp - 1 in [-1, +1]` so `gamma < 1` is
    symmetric around draws (0): faster wins score higher, slower losses hurt less.

    Returns `(advantages [T] float32, value_targets_wp [T] float32 in [0, 1])`.
    """
    v_wp = np.asarray(values_wp, dtype=np.float64)
    t_len = len(v_wp)
    if t_len == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    v_u = 2.0 * v_wp - 1.0
    adv = np.zeros(t_len, dtype=np.float64)
    gae = 0.0
    end_u = (2.0 * outcome_wp - 1.0) if terminated else (2.0 * bootstrap_wp - 1.0)

    for k in range(t_len - 1, -1, -1):
        if k == t_len - 1:
            next_u = end_u
            # Real terminal outcome gets full weight (no extra gamma shrink on the winning move);
            # truncated bootstrap gets gamma discount.
            delta = (next_u if terminated else gamma * next_u) - v_u[k]
            gae = delta
        else:
            delta = gamma * v_u[k + 1] - v_u[k]
            gae = delta + gamma * lam * gae
        adv[k] = gae

    ret_u = np.clip(v_u + adv, -1.0, 1.0)
    ret_wp = 0.5 * (ret_u + 1.0)
    return adv.astype(np.float32), ret_wp.astype(np.float32)


def legal_policy_stats(
    pol_logits: torch.Tensor,
    legal_idx: torch.Tensor,
    legal_mask: torch.Tensor,
    action_slot: torch.Tensor,
    *,
    temp: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact legal-move log-probs, chosen action logp, and entropy.

    Returns:
        logp_t:       float32[B] log pi(action | s) at temperature `temp` (for PPO ratio)
        log_probs_1:  float32[B, M] log pi(a | s) at temperature 1.0 (for KL / entropy)
        probs_1:      float32[B, M] pi(a | s) at temperature 1.0
        entropy_1:    float32[B] Shannon entropy at temperature 1.0 over legal moves
    """
    raw = pol_logits.float().gather(1, legal_idx)
    masked_1 = raw.masked_fill(~legal_mask, float("-inf"))
    log_probs_1 = F.log_softmax(masked_1, dim=-1)
    probs_1 = log_probs_1.exp()
    safe_lp1 = torch.where(legal_mask, log_probs_1, torch.zeros_like(log_probs_1))
    entropy_1 = -(probs_1 * safe_lp1).sum(dim=-1)

    if abs(temp - 1.0) < 1e-6:
        log_probs_t = log_probs_1
    else:
        masked_t = (raw / temp).masked_fill(~legal_mask, float("-inf"))
        log_probs_t = F.log_softmax(masked_t, dim=-1)
    logp_t = log_probs_t.gather(1, action_slot[:, None]).squeeze(1)
    return logp_t, log_probs_1, probs_1, entropy_1


def legal_kl_divergence(
    log_probs: torch.Tensor,
    probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact analytical KL(pi || pi_ref) strictly over legal moves -> float32[B]."""
    diff = torch.where(legal_mask, log_probs - ref_log_probs, torch.zeros_like(log_probs))
    return (probs * diff).sum(dim=-1).clamp_min(0.0)


def build_mpo_target(
    legal_logits: np.ndarray,
    cand_slots: np.ndarray,
    cand_q: np.ndarray,
    *,
    tau: float = 0.03,
    alpha: float = 1.0,
) -> np.ndarray:
    """Tail-preserving MPO / Mirror-Descent 1-ply target distribution over legal moves.

    The top-K evaluated moves (`cand_slots`) keep their collective mass
    `Z_K = sum_{j in K} pi_old(j)`, redistributed via
    `softmax(alpha * legal_logits[cand_slots] + cand_q / tau)`.
    Unevaluated tail moves stay at `pi_old(a)`.

    When `alpha == 1.0` and all `cand_q` are equal, the output equals `pi_old` identically,
    producing zero spurious gradient on quiet moves while shifting mass cleanly off blunders
    and onto tactical wins / mates.
    """
    logits64 = legal_logits.astype(np.float64, copy=False)
    z = logits64 - float(logits64.max())
    pi_old = np.exp(z)
    pi_old /= float(pi_old.sum())

    if len(cand_slots) <= 1:
        return pi_old.astype(np.float32)

    z_k = float(pi_old[cand_slots].sum())
    scores = alpha * logits64[cand_slots] + cand_q.astype(np.float64) / float(tau)
    scores -= float(scores.max())
    w = np.exp(scores)
    w /= float(w.sum())

    q = pi_old.copy()
    q[cand_slots] = z_k * w
    q /= float(q.sum())
    return q.astype(np.float32)


# ---- starting positions --------------------------------------------------------------


class StartPool:
    """Fast reservoir of Eval-DB starting positions (balanced + optional sharp tactical mix).

    Balanced starts satisfy `|cp_0| <= max_cp`. When `tactical_frac > 0`, a second reservoir
    holds sharp MultiPV positions (`moves[:, 1] != NO_MOVE`, `|cp_0| <= tactical_max_cp`,
    `wp(cp_0) - wp(cp_1) >= tactical_min_gap`) from the same deduplicated training shards so
    RL rollouts see forcing tactics alongside quiet openings.
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        max_cp: int = 150,
        tactical_frac: float = 0.0,
        tactical_min_gap: float = 0.25,
        tactical_max_cp: int = 800,
        shards: list[int] | None = None,
        seed: int = 0,
    ) -> None:
        if not 0.0 <= tactical_frac <= 1.0:
            raise ValueError(f"tactical_frac must be in [0, 1], got {tactical_frac}")
        all_shards = sorted(data_dir.glob("shard-*.bin"))
        if not all_shards:
            raise FileNotFoundError(f"no shard-*.bin in {data_dir}")
        if shards is not None:
            paths = [data_dir / f"shard-{s:05d}.bin" for s in shards]
        else:
            paths = all_shards
        self.tactical_frac = float(tactical_frac)
        self.boards_list: list[np.ndarray] = []
        self.flags_list: list[np.ndarray] = []
        tac_boards_list: list[np.ndarray] = []
        tac_flags_list: list[np.ndarray] = []
        for p in paths:
            recs = np.memmap(p, dtype=RECORD_DTYPE, mode="r")
            cp0 = recs["cps"][:, 0].astype(np.int32)
            ok = np.flatnonzero(np.abs(cp0) <= max_cp)
            if len(ok):
                self.boards_list.append(np.array(recs["board"][ok], copy=True))
                self.flags_list.append(np.array(recs["flags"][ok], copy=True))
            if self.tactical_frac > 0.0:
                has_pv2 = recs["moves"][:, 1] != NO_MOVE
                in_band = has_pv2 & (np.abs(cp0) <= tactical_max_cp)
                cand = np.flatnonzero(in_band)
                if len(cand):
                    c0 = np.clip(cp0[cand].astype(np.float64), -10_000.0, 10_000.0)
                    c1 = np.clip(recs["cps"][cand, 1].astype(np.float64), -10_000.0, 10_000.0)
                    wp0 = 1.0 / (1.0 + np.exp(-WP_K * c0))
                    wp1 = 1.0 / (1.0 + np.exp(-WP_K * c1))
                    tac = cand[(wp0 - wp1) >= tactical_min_gap]
                    if len(tac):
                        tac_boards_list.append(np.array(recs["board"][tac], copy=True))
                        tac_flags_list.append(np.array(recs["flags"][tac], copy=True))
        if self.boards_list:
            self.boards = np.concatenate(self.boards_list, axis=0)
            self.flags = np.concatenate(self.flags_list, axis=0)
        else:
            self.boards = np.zeros((0, 32), dtype=np.uint8)
            self.flags = np.zeros(0, dtype=np.uint8)
        if tac_boards_list:
            self.tac_boards = np.concatenate(tac_boards_list, axis=0)
            self.tac_flags = np.concatenate(tac_flags_list, axis=0)
        else:
            self.tac_boards = np.zeros((0, 32), dtype=np.uint8)
            self.tac_flags = np.zeros(0, dtype=np.uint8)
        if len(self.flags) == 0 and len(self.tac_flags) == 0:
            raise ValueError(f"StartPool found 0 eligible positions in {data_dir}")
        self.rng = np.random.default_rng(seed)

    @property
    def n_balanced(self) -> int:
        return len(self.flags)

    @property
    def n_tactical(self) -> int:
        return len(self.tac_flags)

    def __len__(self) -> int:
        return len(self.flags) + len(self.tac_flags)

    def _sample_from(
        self, boards: np.ndarray, flags: np.ndarray, n: int
    ) -> list[chess.Board]:
        out: list[chess.Board] = []
        total = len(flags)
        if n <= 0 or total == 0:
            return out
        while len(out) < n:
            idx = self.rng.integers(0, total, size=max(n - len(out) + 16, 32))
            for i in idx:
                b = record_board(boards[i], int(flags[i]))
                if rules.outcome(b) is None and b.is_valid():
                    out.append(b)
                    if len(out) == n:
                        break
        return out

    def sample(self, n: int) -> list[chess.Board]:
        if self.tactical_frac > 0.0 and len(self.tac_flags) > 0:
            n_tac = int(round(n * self.tactical_frac))
            if len(self.flags) == 0:
                n_tac = n
            n_bal = n - n_tac
            out = self._sample_from(self.boards, self.flags, n_bal)
            out.extend(self._sample_from(self.tac_boards, self.tac_flags, n_tac))
            if len(out) > 1:
                order = self.rng.permutation(len(out))
                out = [out[int(i)] for i in order]
            return out
        return self._sample_from(self.boards, self.flags, n)


# ---- batched GPU inference & rollouts ------------------------------------------------


@torch.inference_mode()
def batch_eval_model(
    model: ChessTransformer,
    boards: list[chess.Board],
    device: torch.device,
    *,
    q_blend: float = 0.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    list[int],
    list[tuple[list[chess.Move], np.ndarray]],
]:
    """Run one batched forward pass; return `(pol, val_wp, boards, flags, legals)`."""
    packed_b: list[np.ndarray] = []
    packed_f: list[int] = []
    legals: list[tuple[list[chess.Move], np.ndarray]] = []
    for b in boards:
        bd, fl = pack_board(b)
        packed_b.append(np.frombuffer(bd, dtype=np.uint8).copy())
        packed_f.append(fl)
        legals.append(legal_moves_encoded(b))

    b_t = torch.from_numpy(np.stack(packed_b)).to(device, non_blocking=device.type == "cuda")
    f_t = torch.tensor(packed_f, dtype=torch.uint8, device=device)
    use_bf16 = device.type == "cuda"
    use_q = q_blend != 0.0 and model.cfg.use_q_head
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        if use_q:
            pol, val_logits, aux = model(b_t, f_t, return_aux=True)
            pol = pol.float() + q_blend * aux["q"].float()
        else:
            pol, val_logits = model(b_t, f_t)
    pol_np = pol.float().cpu().numpy()
    val_np = model.expected_value(val_logits).float().cpu().numpy()
    return pol_np, val_np, packed_b, packed_f, legals


def _sample_action(
    logits: np.ndarray,
    *,
    temp: float,
    rng: np.random.Generator,
    top_p: float = 1.0,
) -> tuple[int, float]:
    """Sample a slot in `0..L-1` from `softmax(logits / temp)` and return `(slot, logp_t)`."""
    if temp <= 0.0:
        slot = int(np.argmax(logits))
        return slot, 0.0
    z = (logits.astype(np.float64) - float(logits.max())) / temp
    # Stable log_softmax at temperature `temp`
    lse = math.log(float(np.exp(z).sum()))
    log_p = z - lse
    probs = np.exp(log_p)
    probs /= probs.sum()
    if 0.0 < top_p < 1.0 and len(probs) > 1:
        order = np.argsort(-probs)
        csum = np.cumsum(probs[order])
        keep = int(np.searchsorted(csum, top_p)) + 1
        keep = max(1, min(keep, len(probs)))
        cand = order[:keep]
        p_cand = probs[cand]
        p_cand /= p_cand.sum()
        slot = int(rng.choice(cand, p=p_cand))
        # Exact logp under the un-truncated softmax so PPO ratio matches legal_policy_stats
        return slot, float(log_p[slot])
    slot = int(rng.choice(len(probs), p=probs))
    return slot, float(log_p[slot])


def parse_opponents(
    spec: str,
    *,
    device: torch.device,
) -> list[OpponentEntry]:
    """Parse `--opponents` like `'self:0.5,ref:0.25,snapshots:0.25'` or `.pt` paths."""
    entries: list[OpponentEntry] = []
    for raw in spec.split(","):
        raw = raw.strip()
        if not raw:
            continue
        if ":" in raw:
            lhs, rhs = raw.rsplit(":", 1)
            weight = float(rhs)
        else:
            lhs, weight = raw, 1.0
        if weight <= 0:
            raise ValueError(f"opponent weight must be > 0, got {raw!r}")
        if lhs in ("self", "ref", "snapshots"):
            entries.append(OpponentEntry(name=lhs, weight=weight, kind=lhs))
        else:
            p = Path(lhs)
            if not p.exists():
                raise FileNotFoundError(f"opponent checkpoint not found: {p}")
            model, _ = load_checkpoint(p, device)
            model.eval()
            entries.append(
                OpponentEntry(name=p.stem, weight=weight, kind="model", path=p, model=model)
            )
    if not entries:
        raise ValueError("at least one opponent is required")
    total_w = sum(e.weight for e in entries)
    for e in entries:
        e.weight /= total_w
    return entries


@dataclass
class _ActiveGame:
    board: chess.Board
    opp_name: str
    opp_kind: str  # "self", "ref", "snapshots", "model"
    opp_model: ChessTransformer | None
    student_white: bool
    plies: int = 0
    # Trajectories: for non-self only white OR black is populated; for self BOTH are populated.
    traj_white: list[StepRecord] = field(default_factory=list)
    traj_black: list[StepRecord] = field(default_factory=list)


@torch.inference_mode()
def batch_eval_values(
    model: ChessTransformer,
    boards_u8: np.ndarray,
    flags_u8: np.ndarray,
    device: torch.device,
    bs: int = 1024,
) -> np.ndarray:
    """Evaluate a model's expected win probability [N] float32 on packed boards."""
    n = len(flags_u8)
    out = np.empty(n, dtype=np.float32)
    use_bf16 = device.type == "cuda"
    model.eval()
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        b = torch.from_numpy(np.ascontiguousarray(boards_u8[i0:i1])).to(
            device, non_blocking=use_bf16
        )
        f = torch.from_numpy(np.ascontiguousarray(flags_u8[i0:i1])).to(
            device, non_blocking=use_bf16
        )
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            _, val_logits = model(b, f)
        out[i0:i1] = model.expected_value(val_logits).float().cpu().numpy()
    return out


def rollout_games(
    student: ChessTransformer,
    ref_model: ChessTransformer,
    opponents: list[OpponentEntry],
    snapshot_model: ChessTransformer | None,
    starts: list[chess.Board],
    *,
    device: torch.device,
    temp: float,
    opp_temp: float,
    max_plies: int,
    gamma: float,
    lam: float,
    rng: np.random.Generator,
    critic_model: ChessTransformer | None = None,
    exiter_k: int = 0,
    exiter_val_model: ChessTransformer | None = None,
    exiter_tau: float = 0.03,
    exiter_alpha: float = 1.0,
    puct_nodes: int = 0,
    puct_cpuct: float = 1.5,
    puct_visit_temp: float = 1.0,
    puct_dirichlet_eps: float = 0.0,
    puct_q_blend: float = 0.0,
    puct_q_top_k: int = 0,
) -> RolloutBatch:
    """Play paired color-swapped games from `starts` and build a GAE-annotated `RolloutBatch`.

    Each start position produces 2 games (White and Black swapped against the assigned
    opponent), so `len(starts)` start positions play `2 * len(starts)` full games.
    """
    student.eval()
    t0 = time.perf_counter()

    # Assign each start pair to an opponent type proportionally to weights
    n_pairs = len(starts)
    opp_list = list(opponents)
    # If snapshots requested but none exist yet, fall back to ref cleanly
    eff_weights = np.array([e.weight for e in opp_list], dtype=np.float64)
    eff_weights /= eff_weights.sum()
    counts = np.floor(eff_weights * n_pairs).astype(int)
    rem = n_pairs - int(counts.sum())
    if rem > 0:
        frac = eff_weights * n_pairs - counts
        for idx in np.argsort(-frac)[:rem]:
            counts[idx] += 1

    games: list[_ActiveGame] = []
    s_idx = 0
    for entry, cnt in zip(opp_list, counts, strict=True):
        use_kind = entry.kind
        use_model = entry.model
        use_name = entry.name
        if use_kind == "snapshots":
            if snapshot_model is not None:
                use_model = snapshot_model
            else:
                use_kind = "ref"
                use_model = ref_model
        elif use_kind == "ref":
            use_model = ref_model

        for _ in range(int(cnt)):
            b0 = starts[s_idx]
            s_idx += 1
            for student_white in (True, False):
                games.append(
                    _ActiveGame(
                        board=b0.copy(stack=False),
                        opp_name=use_name,
                        opp_kind=use_kind,
                        opp_model=use_model,
                        student_white=student_white,
                    )
                )

    active = list(games)
    finished: list[tuple[_ActiveGame, chess.Outcome | None]] = []
    total_moves = 0

    while active:
        # Partition active games by which model moves right now
        stud_games: list[_ActiveGame] = []
        opp_buckets: dict[int, tuple[ChessTransformer, list[_ActiveGame]]] = {}
        for g in active:
            is_white = g.board.turn == chess.WHITE
            to_move_student = (g.opp_kind == "self") or (is_white == g.student_white)
            if to_move_student:
                stud_games.append(g)
            else:
                assert g.opp_model is not None
                mid = id(g.opp_model)
                if mid not in opp_buckets:
                    opp_buckets[mid] = (g.opp_model, [])
                opp_buckets[mid][1].append(g)

        if stud_games:
            if puct_nodes >= 2:
                from ..engines.puct import batched_puct_search

                puct_res = batched_puct_search(
                    [g.board for g in stud_games],
                    student,
                    device,
                    nodes=puct_nodes,
                    c_puct=puct_cpuct,
                    q_blend=puct_q_blend,
                    q_top_k=puct_q_top_k,
                    visit_temp=puct_visit_temp,
                    dirichlet_alpha=0.3 if puct_dirichlet_eps > 0.0 else 0.0,
                    dirichlet_eps=puct_dirichlet_eps,
                    batch_leaves_per_tree=1,
                    rng=rng,
                )
                for g, res in zip(stud_games, puct_res, strict=True):
                    pb, pf = pack_board(g.board)
                    if temp <= 0.0 or len(res.moves) == 1:
                        slot = res.best_slot
                    else:
                        probs = np.power(
                            np.maximum(res.target_probs.astype(np.float64), 1e-12),
                            1.0 / max(temp, 1e-3),
                        )
                        probs /= float(probs.sum())
                        slot = int(rng.choice(len(res.moves), p=probs))
                    prior_top = int(np.argmax(res.priors))
                    puct_top = res.best_slot
                    logp = float(math.log(max(float(res.priors[slot]), 1e-12)))
                    rec = StepRecord(
                        board=np.frombuffer(pb, dtype=np.uint8).copy(),
                        flags=pf,
                        legal_idx=res.move_idx,
                        action_slot=slot,
                        old_logp=logp,
                        value=float(res.root_value),
                        puct_target=res.target_probs,
                        puct_flipped=(puct_top != prior_top),
                        puct_dq=float(res.q_values[puct_top] - res.q_values[prior_top]),
                    )
                    if g.board.turn == chess.WHITE:
                        g.traj_white.append(rec)
                    else:
                        g.traj_black.append(rec)
                    g.board.push(res.moves[slot])
                    g.plies += 1
                    total_moves += 1
            else:
                pol_np, val_np, p_b, p_f, legals = batch_eval_model(
                    student, [g.board for g in stud_games], device
                )
                for i, g in enumerate(stud_games):
                    mvs, idx = legals[i]
                    legal_logits = pol_np[i, idx]
                    slot, logp = _sample_action(legal_logits, temp=temp, rng=rng)
                    old_leg_f32: np.ndarray | None = None
                    cand_slots: np.ndarray | None = None
                    cand_term_q: np.ndarray | None = None
                    cand_boards: list[np.ndarray] | None = None
                    cand_flags: list[int] | None = None
                    if exiter_k >= 2:
                        old_leg_f32 = legal_logits.astype(np.float32, copy=True)
                        k_cand = min(exiter_k, len(mvs))
                        cand_slots = np.argsort(-old_leg_f32)[:k_cand].astype(np.int32)
                        cand_term_q = np.full(k_cand, np.nan, dtype=np.float32)
                        cand_boards = []
                        cand_flags = []
                        mover = g.board.turn
                        for ci, cslot in enumerate(cand_slots):
                            g.board.push(mvs[int(cslot)])
                            cout = rules.outcome(g.board)
                            if cout is not None:
                                if cout.winner is None:
                                    cand_term_q[ci] = 0.5
                                else:
                                    cand_term_q[ci] = 1.0 if cout.winner == mover else 0.0
                            else:
                                cbd, cfl = pack_board(g.board)
                                cand_boards.append(np.frombuffer(cbd, dtype=np.uint8).copy())
                                cand_flags.append(cfl)
                            g.board.pop()
                    rec = StepRecord(
                        board=p_b[i],
                        flags=p_f[i],
                        legal_idx=idx.astype(np.int64, copy=False),
                        action_slot=slot,
                        old_logp=logp,
                        value=float(val_np[i]),
                        old_legal_logits=old_leg_f32,
                        cand_slots=cand_slots,
                        cand_term_q=cand_term_q,
                        cand_boards=cand_boards,
                        cand_flags=cand_flags,
                    )
                    if g.board.turn == chess.WHITE:
                        g.traj_white.append(rec)
                    else:
                        g.traj_black.append(rec)
                    g.board.push(mvs[slot])
                    g.plies += 1
                    total_moves += 1

        for opp_model, ogames in opp_buckets.values():
            pol_np, _val_np, _pb, _pf, legals = batch_eval_model(
                opp_model, [g.board for g in ogames], device
            )
            for i, g in enumerate(ogames):
                mvs, idx = legals[i]
                slot, _ = _sample_action(pol_np[i, idx], temp=opp_temp, rng=rng)
                g.board.push(mvs[slot])
                g.plies += 1
                total_moves += 1

        still: list[_ActiveGame] = []
        for g in active:
            out = rules.outcome(g.board)
            if out is not None or g.plies >= max_plies:
                finished.append((g, out))
            else:
                still.append(g)
        active = still

    # If a separate/frozen/external critic is supplied, score all student states & truncated
    # boards in one fast GPU pass before computing GAE.
    val_model = critic_model if critic_model is not None else student
    if val_model is not student:
        all_recs: list[StepRecord] = []
        for g, _ in finished:
            all_recs.extend(g.traj_white)
            all_recs.extend(g.traj_black)
        if all_recs:
            c_boards = np.stack([s.board for s in all_recs])
            c_flags = np.array([s.flags for s in all_recs], dtype=np.uint8)
            c_vals = batch_eval_values(val_model, c_boards, c_flags, device)
            for s, v in zip(all_recs, c_vals, strict=True):
                s.value = float(v)

    # Evaluate terminal/truncated boards once in a batch for clean value bootstrapping
    trunc_indices = [i for i, (_, out) in enumerate(finished) if out is None]
    trunc_vals: dict[int, float] = {}
    if trunc_indices:
        _, t_val_np, _, _, _ = batch_eval_model(
            val_model, [finished[i][0].board for i in trunc_indices], device
        )
        for i, v in zip(trunc_indices, t_val_np, strict=True):
            trunc_vals[i] = float(v)

    # Assemble flattened StepRecords + GAE advantages & value targets + rich stats
    all_steps: list[StepRecord] = []
    all_adv: list[np.ndarray] = []
    all_ret: list[np.ndarray] = []

    opp_scores: dict[str, list[float]] = {}
    term_counts = {"checkmate": 0, "draw": 0, "max_plies": 0}
    total_plies = 0

    for idx_f, (g, out) in enumerate(finished):
        total_plies += g.plies
        terminated = out is not None
        if out is None:
            term_counts["max_plies"] += 1
            # White's bootstrap score from the final board
            v_mover = trunc_vals[idx_f]
            white_boot = v_mover if g.board.turn == chess.WHITE else (1.0 - v_mover)
            white_z = 0.5
        else:
            if out.winner is None:
                term_counts["draw"] += 1
                white_z = 0.5
            else:
                term_counts["checkmate"] += 1
                white_z = 1.0 if out.winner == chess.WHITE else 0.0
            white_boot = white_z

        if g.opp_kind == "self":
            # Both White and Black are student trajectories
            for traj, z_side, boot_side in (
                (g.traj_white, white_z, white_boot),
                (g.traj_black, 1.0 - white_z, 1.0 - white_boot),
            ):
                if traj:
                    adv, ret = compute_gae(
                        [s.value for s in traj],
                        outcome_wp=z_side,
                        terminated=terminated,
                        bootstrap_wp=boot_side,
                        gamma=gamma,
                        lam=lam,
                    )
                    all_steps.extend(traj)
                    all_adv.append(adv)
                    all_ret.append(ret)
            opp_scores.setdefault("self", []).append(0.5)
        else:
            traj = g.traj_white if g.student_white else g.traj_black
            z_side = white_z if g.student_white else (1.0 - white_z)
            boot_side = white_boot if g.student_white else (1.0 - white_boot)
            if traj:
                adv, ret = compute_gae(
                    [s.value for s in traj],
                    outcome_wp=z_side,
                    terminated=terminated,
                    bootstrap_wp=boot_side,
                    gamma=gamma,
                    lam=lam,
                )
                all_steps.extend(traj)
                all_adv.append(adv)
                all_ret.append(ret)
            opp_scores.setdefault(g.opp_name, []).append(z_side)

    n_steps = len(all_steps)
    max_legal = max(len(s.legal_idx) for s in all_steps)
    board_arr = np.stack([s.board for s in all_steps])
    flags_arr = np.array([s.flags for s in all_steps], dtype=np.uint8)
    legal_idx_arr = np.zeros((n_steps, max_legal), dtype=np.int64)
    legal_mask_arr = np.zeros((n_steps, max_legal), dtype=np.bool_)
    action_slot_arr = np.empty(n_steps, dtype=np.int64)
    old_logp_arr = np.empty(n_steps, dtype=np.float32)

    for i, s in enumerate(all_steps):
        k = len(s.legal_idx)
        legal_idx_arr[i, :k] = s.legal_idx
        legal_mask_arr[i, :k] = True
        action_slot_arr[i] = s.action_slot
        old_logp_arr[i] = s.old_logp

    target_probs_t: torch.Tensor | None = None
    exiter_stats: dict[str, float] = {}
    if puct_nodes >= 2:
        target_probs_arr = np.zeros((n_steps, max_legal), dtype=np.float32)
        flips = 0
        dq_sum = 0.0
        for i, s in enumerate(all_steps):
            assert s.puct_target is not None
            k = len(s.puct_target)
            target_probs_arr[i, :k] = s.puct_target
            flips += int(s.puct_flipped)
            dq_sum += float(s.puct_dq)
        target_probs_t = torch.from_numpy(target_probs_arr)
        exiter_stats = {
            "ex_flip_rate": flips / max(n_steps, 1),
            "ex_dq": dq_sum / max(n_steps, 1),
        }
    elif exiter_k >= 2:
        t_ex = time.perf_counter()
        flat_cb: list[np.ndarray] = []
        flat_cf: list[int] = []
        for s in all_steps:
            if s.cand_boards:
                flat_cb.extend(s.cand_boards)
                flat_cf.extend(s.cand_flags or [])
        child_vals = np.empty(0, dtype=np.float32)
        if flat_cb:
            ex_vmodel = exiter_val_model if exiter_val_model is not None else student
            child_vals = batch_eval_values(
                ex_vmodel,
                np.stack(flat_cb),
                np.array(flat_cf, dtype=np.uint8),
                device,
                bs=2048,
            )

        target_probs_arr = np.zeros((n_steps, max_legal), dtype=np.float32)
        cursor = 0
        flips = 0
        dq_sum = 0.0
        for i, s in enumerate(all_steps):
            assert s.old_legal_logits is not None
            assert s.cand_slots is not None
            assert s.cand_term_q is not None
            k_cand = len(s.cand_slots)
            cand_q = np.empty(k_cand, dtype=np.float32)
            for ci in range(k_cand):
                tq = float(s.cand_term_q[ci])
                if math.isnan(tq):
                    cand_q[ci] = 1.0 - float(child_vals[cursor])
                    cursor += 1
                else:
                    cand_q[ci] = tq
            q_dist = build_mpo_target(
                s.old_legal_logits,
                s.cand_slots,
                cand_q,
                tau=exiter_tau,
                alpha=exiter_alpha,
            )
            target_probs_arr[i, : len(q_dist)] = q_dist
            old_top = int(s.cand_slots[0])
            new_top = int(np.argmax(q_dist))
            if new_top != old_top:
                flips += 1
            best_q = float(cand_q.max())
            dq_sum += best_q - float(cand_q[0])
        assert cursor == len(child_vals)
        target_probs_t = torch.from_numpy(target_probs_arr)
        exiter_stats = {
            "exiter_s": time.perf_counter() - t_ex,
            "ex_flip_rate": flips / max(n_steps, 1),
            "ex_dq": dq_sum / max(n_steps, 1),
        }

    wall = max(time.perf_counter() - t0, 1e-6)
    n_games = len(finished)
    stats: dict[str, float] = {
        "games": float(n_games),
        "steps": float(n_steps),
        "moves_per_s": total_moves / wall,
        "games_per_s": n_games / wall,
        "avg_plies": total_plies / max(n_games, 1),
        "mate_rate": term_counts["checkmate"] / max(n_games, 1),
        "draw_rate": term_counts["draw"] / max(n_games, 1),
        "trunc_rate": term_counts["max_plies"] / max(n_games, 1),
        "rollout_s": wall,
        **exiter_stats,
    }
    for name, scs in opp_scores.items():
        if name != "self":
            stats[f"score_{name}"] = float(np.mean(scs))

    return RolloutBatch(
        board=torch.from_numpy(board_arr),
        flags=torch.from_numpy(flags_arr),
        legal_idx=torch.from_numpy(legal_idx_arr),
        legal_mask=torch.from_numpy(legal_mask_arr),
        action_slot=torch.from_numpy(action_slot_arr),
        old_logp=torch.from_numpy(old_logp_arr),
        advantages=torch.from_numpy(np.concatenate(all_adv)),
        value_targets=torch.from_numpy(np.concatenate(all_ret)),
        stats=stats,
        target_probs=target_probs_t,
    )


# ---- PPO update ----------------------------------------------------------------------


@torch.inference_mode()
def compute_ref_outputs(
    ref_model: ChessTransformer,
    batch: RolloutBatch,
    device: torch.device,
    *,
    need_pol: bool = True,
    need_val: bool = False,
    need_q: bool = False,
    bs: int = 1024,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Precompute `ref` legal log-probs (`[N, M]`), values (`[N]`), and/or Q probs (`[N, M]`)."""
    need_q = need_q and ref_model.cfg.use_q_head
    if not need_pol and not need_val and not need_q:
        return None, None, None
    n = batch.board.shape[0]
    m = batch.legal_idx.shape[1]
    out_lp = torch.empty((n, m), dtype=torch.float32) if need_pol else None
    out_val = torch.empty(n, dtype=torch.float32) if need_val else None
    out_q = torch.empty((n, m), dtype=torch.float32) if need_q else None
    use_bf16 = device.type == "cuda"
    ref_model.eval()
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        b = batch.board[i0:i1].to(device, non_blocking=use_bf16)
        f = batch.flags[i0:i1].to(device, non_blocking=use_bf16)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if need_q:
                pol, val_logits, aux = ref_model(b, f, return_aux=True)
            else:
                pol, val_logits = ref_model(b, f)
                aux = None
        if out_lp is not None or out_q is not None:
            l_idx = batch.legal_idx[i0:i1].to(device, non_blocking=use_bf16)
            l_msk = batch.legal_mask[i0:i1].to(device, non_blocking=use_bf16)
            if out_lp is not None:
                raw = pol.float().gather(1, l_idx).masked_fill(~l_msk, float("-inf"))
                out_lp[i0:i1] = F.log_softmax(raw, dim=-1).cpu()
            if out_q is not None and aux is not None and "q" in aux:
                q_leg = torch.sigmoid(aux["q"].float().gather(1, l_idx))
                out_q[i0:i1] = torch.where(l_msk, q_leg, torch.zeros_like(q_leg)).cpu()
        if out_val is not None:
            out_val[i0:i1] = ref_model.expected_value(val_logits).float().cpu()
    return out_lp, out_val, out_q


@torch.inference_mode()
def compute_ref_log_probs(
    ref_model: ChessTransformer,
    batch: RolloutBatch,
    device: torch.device,
    bs: int = 1024,
) -> torch.Tensor:
    """Precompute `ref` legal-move log-probs at T=1.0 on CPU (`float32[N, M]`)."""
    out_lp, _, _ = compute_ref_outputs(
        ref_model, batch, device, need_pol=True, need_val=False, need_q=False, bs=bs
    )
    assert out_lp is not None
    return out_lp


def ppo_update(
    model: ChessTransformer,
    ref_model: ChessTransformer,
    optimizers: list[torch.optim.Optimizer],
    batch: RolloutBatch,
    *,
    device: torch.device,
    temp: float,
    ppo_epochs: int,
    minibatch_size: int,
    clip_eps: float,
    kl_coef: float,
    val_coef: float,
    ent_coef: float,
    grad_clip: float,
    ppo_coef: float = 1.0,
    exiter_coef: float = 0.0,
    val_head_coef: float = 0.0,
    val_head_ref_mix: float = 0.7,
    q_head_coef: float = 0.0,
    q_head_ref_mix: float = 1.0,
    ema_model: ChessTransformer | None = None,
    ema_decay: float = 0.0,
    anchor_iter=None,
    anchor_coef: float = 0.0,
    teacher_policy: float = 1.0,
    teacher_value: float = 0.5,
    critic_model: ChessTransformer | None = None,
    critic_optimizers: list[torch.optim.Optimizer] | None = None,
    train_model: torch.nn.Module | None = None,
    train_critic: torch.nn.Module | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Run `ppo_epochs` of minibatch PPO + MPO ExIter + legal KL + detached/shared value/Q."""
    raw_model = getattr(model, "_orig_mod", model)
    train_sep_critic = critic_model is not None and critic_optimizers is not None
    train_shared_val = val_coef > 0.0 and not train_sep_critic
    train_detached_vh = val_head_coef > 0.0 and not train_shared_val
    train_detached_qh = q_head_coef > 0.0 and raw_model.cfg.use_q_head
    use_exiter = exiter_coef > 0.0 and batch.target_probs is not None
    fwd_model = train_model if train_model is not None else model
    fwd_critic = train_critic if train_critic is not None else critic_model
    drop_partial = (train_model is not None) or (train_critic is not None)

    ref_lp_all, ref_val_all, ref_q_all = compute_ref_outputs(
        ref_model,
        batch,
        device,
        need_pol=(kl_coef > 0.0),
        need_val=(train_detached_vh and val_head_ref_mix > 0.0),
        need_q=train_detached_qh,
    )

    adv_all = batch.advantages.float()
    adv_norm = (adv_all - adv_all.mean()) / (adv_all.std().clamp_min(1e-6))

    n = batch.board.shape[0]
    use_bf16 = device.type == "cuda"
    model.train()
    if train_sep_critic:
        assert critic_model is not None
        critic_model.train()

    tot_pg = tot_ex = tot_val = tot_vh = tot_qh = 0.0
    tot_kl = tot_ent = tot_clip = tot_anc = tot_vmae = 0.0
    n_mb = 0
    local_rng = rng if rng is not None else np.random.default_rng(0)

    for _ep in range(ppo_epochs):
        perm = local_rng.permutation(n)
        for i0 in range(0, n, minibatch_size):
            idx_np = perm[i0 : i0 + minibatch_size]
            if drop_partial and len(idx_np) < minibatch_size:
                continue
            if len(idx_np) < max(1, minibatch_size // 4):
                continue
            idx = torch.from_numpy(idx_np)
            b = batch.board[idx].to(device, non_blocking=use_bf16)
            f = batch.flags[idx].to(device, non_blocking=use_bf16)
            l_idx = batch.legal_idx[idx].to(device, non_blocking=use_bf16)
            l_msk = batch.legal_mask[idx].to(device, non_blocking=use_bf16)
            a_slot = batch.action_slot[idx].to(device, non_blocking=use_bf16)
            old_lp = batch.old_logp[idx].to(device, non_blocking=use_bf16)
            adv = adv_norm[idx].to(device, non_blocking=use_bf16)
            v_tgt = batch.value_targets[idx].to(device, non_blocking=use_bf16)

            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                if train_detached_qh:
                    pol_logits, val_logits, aux = fwd_model(
                        b,
                        f,
                        return_aux=True,
                        detach_value_trunk=train_detached_vh,
                        detach_q_trunk=True,
                    )
                    q_logits = aux.get("q")
                else:
                    pol_logits, val_logits = fwd_model(b, f, detach_value_trunk=train_detached_vh)
                    q_logits = None

            new_lp, lp1, p1, ent = legal_policy_stats(pol_logits, l_idx, l_msk, a_slot, temp=temp)
            if ppo_coef > 0.0:
                ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_loss = -torch.minimum(surr1, surr2).mean()
                clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
            else:
                pg_loss = pol_logits.new_zeros(())
                clip_frac = 0.0

            if use_exiter:
                assert batch.target_probs is not None
                tgt_p = batch.target_probs[idx].to(device, non_blocking=use_bf16)
                safe_lp1 = torch.where(l_msk, lp1, torch.zeros_like(lp1))
                safe_log_tgt = torch.where(
                    tgt_p > 1e-12, tgt_p.clamp_min(1e-12).log(), torch.zeros_like(tgt_p)
                )
                exiter_loss = (tgt_p * (safe_log_tgt - safe_lp1)).sum(dim=-1).mean()
            else:
                exiter_loss = pg_loss.new_zeros(())

            ent_mean = ent.mean()

            if kl_coef > 0.0 and ref_lp_all is not None:
                ref_lp = ref_lp_all[idx].to(device, non_blocking=use_bf16)
                kl_mean = legal_kl_divergence(lp1, p1, ref_lp, l_msk).mean()
            else:
                kl_mean = pg_loss.new_zeros(())

            if train_shared_val:
                v_hl = hl_gauss_target(
                    v_tgt,
                    num_bins=raw_model.cfg.value_bins,
                    mode=raw_model.cfg.value_bin_mode,
                )
                val_loss = -(v_hl * F.log_softmax(val_logits.float(), dim=-1)).sum(dim=-1).mean()
            else:
                val_loss = pg_loss.new_zeros(())

            if train_detached_vh:
                if ref_val_all is not None and val_head_ref_mix > 0.0:
                    ref_v = ref_val_all[idx].to(device, non_blocking=use_bf16)
                    vh_tgt = val_head_ref_mix * ref_v + (1.0 - val_head_ref_mix) * v_tgt
                else:
                    vh_tgt = v_tgt
                vh_hl = hl_gauss_target(
                    vh_tgt,
                    num_bins=raw_model.cfg.value_bins,
                    mode=raw_model.cfg.value_bin_mode,
                )
                vh_loss = -(vh_hl * F.log_softmax(val_logits.float(), dim=-1)).sum(dim=-1).mean()
            else:
                vh_loss = pg_loss.new_zeros(())

            if train_detached_qh and q_logits is not None and ref_q_all is not None:
                q_pred = q_logits.float().gather(1, l_idx)
                q_tgt = ref_q_all[idx].to(device, non_blocking=use_bf16)
                if q_head_ref_mix < 1.0:
                    q_tgt = q_tgt.clone()
                    ar = torch.arange(q_tgt.shape[0], device=device)
                    q_tgt[ar, a_slot] = (
                        q_head_ref_mix * q_tgt[ar, a_slot] + (1.0 - q_head_ref_mix) * v_tgt
                    )
                q_bce = F.binary_cross_entropy_with_logits(q_pred, q_tgt, reduction="none")
                msk_f = l_msk.float()
                qh_loss = (q_bce * msk_f).sum() / msk_f.sum().clamp_min(1.0)
            else:
                qh_loss = pg_loss.new_zeros(())

            with torch.no_grad():
                v_pred = raw_model.expected_value(val_logits)
                vmae = float((v_pred - v_tgt).abs().mean().item())

            loss = (
                ppo_coef * pg_loss
                + exiter_coef * exiter_loss
                + (val_coef * val_loss if train_shared_val else 0.0)
                + (val_head_coef * vh_loss if train_detached_vh else 0.0)
                + (q_head_coef * qh_loss if train_detached_qh else 0.0)
                + kl_coef * kl_mean
                - ent_coef * ent_mean
            )

            anc_val = 0.0
            if anchor_iter is not None and anchor_coef > 0.0:
                abatch = next(anchor_iter)
                ab, af, am, acp, arep = _to_tensors(abatch, device)
                ateacher = _teacher_tensors(abatch, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    aloss, _, _, _ = compute_losses(
                        model,
                        ab,
                        af,
                        am,
                        acp,
                        arep,
                        teacher=ateacher,
                        teacher_policy=teacher_policy if ateacher is not None else 0.0,
                        teacher_value=teacher_value if ateacher is not None else 0.0,
                    )
                loss = loss + anchor_coef * aloss
                anc_val = float(aloss.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            for opt in optimizers:
                opt.step()

            if train_sep_critic:
                assert critic_model is not None and critic_optimizers is not None
                assert fwd_critic is not None
                for copt in critic_optimizers:
                    copt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, c_val_logits = fwd_critic(b, f)
                c_hl = hl_gauss_target(
                    v_tgt,
                    num_bins=critic_model.cfg.value_bins,
                    mode=critic_model.cfg.value_bin_mode,
                )
                c_loss = -(c_hl * F.log_softmax(c_val_logits.float(), dim=-1)).sum(dim=-1).mean()
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic_model.parameters(), grad_clip)
                for copt in critic_optimizers:
                    copt.step()
                val_loss = c_loss.detach()
                with torch.no_grad():
                    vmae = float((critic_model.expected_value(c_val_logits) - v_tgt).abs().mean())

            if ema_model is not None and ema_decay > 0.0:
                with torch.no_grad():
                    for pe, p in zip(ema_model.parameters(), raw_model.parameters(), strict=True):
                        pe.lerp_(p.data, 1.0 - ema_decay)

            tot_pg += float(pg_loss.item())
            tot_ex += float(exiter_loss.item())
            tot_val += float(val_loss.item())
            tot_vh += float(vh_loss.item())
            tot_qh += float(qh_loss.item())
            tot_kl += float(kl_mean.item())
            tot_ent += float(ent_mean.item())
            tot_clip += clip_frac
            tot_anc += anc_val
            tot_vmae += vmae
            n_mb += 1

    denom = max(n_mb, 1)
    return {
        "pg_loss": tot_pg / denom,
        "exiter_loss": tot_ex / denom,
        "val_loss": tot_val / denom,
        "vh_loss": tot_vh / denom,
        "qh_loss": tot_qh / denom,
        "kl": tot_kl / denom,
        "ent": tot_ent / denom,
        "clip_frac": tot_clip / denom,
        "anc_loss": tot_anc / denom,
        "vmae_ret": tot_vmae / denom,
        "minibatches": float(n_mb),
    }


# ---- fast GPU evaluation inside RL loop ----------------------------------------------


@torch.inference_mode()
def eval_greedy_vs_ref(
    model: ChessTransformer,
    ref_model: ChessTransformer,
    starts: list[chess.Board],
    device: torch.device,
    max_plies: int = 200,
    *,
    q_blend: float = 0.0,
) -> tuple[float, int, int, int]:
    """Deterministic greedy color-swapped match vs. `ref_model` (`2 * len(starts)` games)."""
    model.eval()
    ref_model.eval()
    active: list[tuple[chess.Board, bool, int]] = []
    for b0 in starts:
        active.append((b0.copy(stack=False), True, 0))
        active.append((b0.copy(stack=False), False, 0))

    wins = draws = losses = 0
    while active:
        m_list: list[int] = []
        r_list: list[int] = []
        for idx, (b, m_white, _) in enumerate(active):
            if (b.turn == chess.WHITE) == m_white:
                m_list.append(idx)
            else:
                r_list.append(idx)

        if m_list:
            pol_np, _, _, _, legals = batch_eval_model(
                model, [active[i][0] for i in m_list], device, q_blend=q_blend
            )
            for k, gi in enumerate(m_list):
                mvs, midx = legals[k]
                active[gi][0].push(mvs[int(np.argmax(pol_np[k, midx]))])
                active[gi] = (active[gi][0], active[gi][1], active[gi][2] + 1)

        if r_list:
            pol_np, _, _, _, legals = batch_eval_model(
                ref_model, [active[i][0] for i in r_list], device, q_blend=q_blend
            )
            for k, gi in enumerate(r_list):
                mvs, midx = legals[k]
                active[gi][0].push(mvs[int(np.argmax(pol_np[k, midx]))])
                active[gi] = (active[gi][0], active[gi][1], active[gi][2] + 1)

        still = []
        for b, m_white, plies in active:
            out = rules.outcome(b)
            if out is not None:
                if out.winner is None:
                    draws += 1
                elif (out.winner == chess.WHITE) == m_white:
                    wins += 1
                else:
                    losses += 1
            elif plies >= max_plies:
                draws += 1
            else:
                still.append((b, m_white, plies))
        active = still

    total = wins + draws + losses
    return (wins + 0.5 * draws) / max(total, 1), wins, draws, losses


@torch.inference_mode()
def eval_puzzles_fast(
    model: ChessTransformer,
    puzzles: list,
    device: torch.device,
    *,
    q_blend: float = 0.0,
) -> float:
    """Fast batched GPU evaluation on DeepMind puzzles (exact mate-in-1 rule)."""
    model.eval()
    # Active puzzles: (board, moves_tuple, next_idx)
    active = []
    for p in puzzles:
        b = chess.Board(p.fen)
        b.push(chess.Move.from_uci(p.moves[0]))
        active.append([b, p.moves, 1])

    solved = 0
    while active:
        pol_np, _, _, _, legals = batch_eval_model(
            model, [a[0] for a in active], device, q_blend=q_blend
        )
        nxt = []
        for i, (b, moves, idx) in enumerate(active):
            mvs, midx = legals[i]
            pred = mvs[int(np.argmax(pol_np[i, midx]))]
            expected = moves[idx]
            if pred.uci() != expected:
                b.push(pred)
                if b.is_checkmate():
                    solved += 1
                continue
            b.push(pred)
            if idx + 1 >= len(moves):
                solved += 1
                continue
            # Opponent reply
            b.push(chess.Move.from_uci(moves[idx + 1]))
            if idx + 2 >= len(moves):
                solved += 1
            else:
                nxt.append([b, moves, idx + 2])
        active = nxt
    return solved / max(len(puzzles), 1)


@torch.inference_mode()
def eval_valid_slice(
    model: ChessTransformer,
    valid_path: Path,
    device: torch.device,
    limit: int = 8192,
) -> tuple[float, float]:
    """Return `(sf_top1, val_mae)` on the first `limit` positions of `valid.bin`."""
    recs = np.memmap(valid_path, dtype=RECORD_DTYPE, mode="r")[:limit]
    b_all = torch.from_numpy(np.array(recs["board"], copy=True))
    f_all = torch.from_numpy(np.array(recs["flags"], copy=True))
    m0 = np.array(recs["moves"][:, 0], dtype=np.int64)
    wp = 1.0 / (1.0 + np.exp(-WP_K * np.clip(recs["cps"][:, 0].astype(np.float64), -10000, 10000)))

    model.eval()
    use_bf16 = device.type == "cuda"
    hits = 0
    mae_sum = 0.0
    for i0 in range(0, len(recs), 1024):
        i1 = min(i0 + 1024, len(recs))
        b = b_all[i0:i1].to(device, non_blocking=use_bf16)
        f = f_all[i0:i1].to(device, non_blocking=use_bf16)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pol, val = model(b, f)
        pred_m = pol.argmax(dim=-1).cpu().numpy()
        pred_v = model.expected_value(val).float().cpu().numpy()
        hits += int((pred_m == m0[i0:i1]).sum())
        mae_sum += float(np.abs(pred_v - wp[i0:i1]).sum())
    return hits / len(recs), mae_sum / len(recs)


# ---- CLI & training loop -------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Outcome-based RL (PPO + GAE) via GPU self-play.")
    ap.add_argument("name", help="Run / checkpoint name (saved to data/models/<name>.pt)")
    ap.add_argument("--init", type=Path, required=True, help="Starting pretrained .pt checkpoint")
    ap.add_argument(
        "--ref-init",
        type=Path,
        default=None,
        help="Optional separate frozen reference .pt for KL & eval (defaults to --init)",
    )
    ap.add_argument(
        "--data",
        type=Path,
        default=DATASETS_DIR / "eval-d20-full",
        help="Eval-DB dataset dir (used for balanced starting positions & valid.bin)",
    )
    ap.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional BT4 label dir for supervised anchor batches",
    )
    ap.add_argument(
        "--start-shards",
        default="4-9",
        help="Shard range for sampling starting positions (e.g. '4-9')",
    )
    ap.add_argument("--max-cp", type=int, default=150, help="Max |cp| for balanced start positions")
    ap.add_argument(
        "--tactical-frac",
        type=float,
        default=0.0,
        help="Fraction of start pairs sampled from sharp tactical MultiPV positions (0..1)",
    )
    ap.add_argument(
        "--tactical-min-gap",
        type=float,
        default=0.25,
        help="Min wp(cp0) - wp(cp1) gap for sharp tactical start positions",
    )
    ap.add_argument(
        "--tactical-max-cp",
        type=int,
        default=800,
        help="Max |cp0| for sharp tactical start positions",
    )
    ap.add_argument(
        "--opponents",
        default="self:0.5,ref:0.25,snapshots:0.25",
        help="Weighted opponent pool: 'self:w,ref:w,snapshots:w,path/to/net.pt:w'",
    )
    ap.add_argument("--iters", type=int, default=60, help="Number of rollout+PPO iterations")
    ap.add_argument(
        "--games-per-iter",
        type=int,
        default=512,
        help="Total games per iteration (must be even; played as color-swapped pairs)",
    )
    ap.add_argument("--max-plies", type=int, default=200, help="Max plies before truncation")
    ap.add_argument("--temp", type=float, default=0.45, help="Student rollout temperature")
    ap.add_argument("--opp-temp", type=float, default=0.30, help="Opponent rollout temperature")
    ap.add_argument("--gamma", type=float, default=0.995, help="Discount factor in [-1, 1] space")
    ap.add_argument("--lam", type=float, default=0.92, help="GAE lambda")
    ap.add_argument("--ppo-epochs", type=int, default=2, help="PPO epochs per rollout batch")
    ap.add_argument("--minibatch", type=int, default=1024, help="PPO minibatch size")
    ap.add_argument("--clip-eps", type=float, default=0.15, help="PPO clip epsilon")
    ap.add_argument("--ppo-coef", type=float, default=1.0, help="PPO policy gradient weight")
    ap.add_argument("--kl-coef", type=float, default=0.05, help="Legal-move KL penalty weight")
    ap.add_argument(
        "--exiter-k",
        type=int,
        default=0,
        help="1-ply MPO Expert Iteration top-K legal moves (0 = disabled, >=2 = enabled)",
    )
    ap.add_argument(
        "--exiter-coef", type=float, default=0.0, help="MPO Expert Iteration loss weight"
    )
    ap.add_argument(
        "--exiter-tau",
        type=float,
        default=0.03,
        help="MPO temperature on 1-ply Q win-prob (smaller = sharper preference for better Q)",
    )
    ap.add_argument(
        "--exiter-alpha",
        type=float,
        default=1.0,
        help="MPO prior logit weight (1.0 = exact identity fixed point when Qs are equal)",
    )
    ap.add_argument(
        "--exiter-val",
        choices=("actor", "ref", "critic"),
        default="actor",
        help="Value network used to score 1-ply ExIter child boards",
    )
    ap.add_argument(
        "--puct-nodes",
        type=int,
        default=0,
        help="GPU-batched PUCT Expert Iteration nodes/move (0 = disabled, >=2 = enabled)",
    )
    ap.add_argument("--puct-cpuct", type=float, default=1.5, help="PUCT exploration constant")
    ap.add_argument(
        "--puct-visit-temp",
        type=float,
        default=1.0,
        help="Temperature on PUCT root visit counts for ExIter policy target",
    )
    ap.add_argument(
        "--puct-dirichlet-eps",
        type=float,
        default=0.15,
        help="Root Dirichlet noise fraction during PUCT ExIter rollouts (0 = off)",
    )
    ap.add_argument(
        "--puct-q-blend",
        type=float,
        default=0.0,
        help="Optional 0-ply Q(s, a) prior blend inside PUCT search",
    )
    ap.add_argument(
        "--puct-q-top-k",
        type=int,
        default=0,
        help="Optional top-K policy guard for --puct-q-blend",
    )
    ap.add_argument(
        "--critic",
        default="separate",
        help="GAE critic: 'separate' (detached copy), 'frozen' (ref), 'shared', or .pt path",
    )
    ap.add_argument("--critic-lr", type=float, default=5e-5, help="LR for --critic separate")
    ap.add_argument("--val-coef", type=float, default=0.25, help="Value loss weight (shared)")
    ap.add_argument(
        "--val-head-coef",
        type=float,
        default=0.0,
        help="Detached actor val_head co-adaptation loss weight (zero gradient into trunk)",
    )
    ap.add_argument(
        "--val-head-ref-mix",
        type=float,
        default=0.7,
        help="Mix of ref value (vs GAE return) for detached val_head co-adaptation target",
    )
    ap.add_argument(
        "--q-head-coef",
        type=float,
        default=0.0,
        help="Detached actor q_head co-adaptation BCE weight (zero gradient into trunk)",
    )
    ap.add_argument(
        "--q-head-ref-mix",
        type=float,
        default=1.0,
        help="Mix of ref Q (vs GAE return on played move) for detached q_head co-adaptation",
    )
    ap.add_argument(
        "--eval-q-blend",
        type=float,
        default=0.0,
        help="Optional q_blend also tracked during periodic puzzle eval (0 = disabled)",
    )
    ap.add_argument("--ent-coef", type=float, default=0.0, help="Legal-move entropy bonus weight")
    ap.add_argument(
        "--anchor-coef", type=float, default=0.0, help="Supervised Eval-DB anchor weight"
    )
    ap.add_argument("--anchor-bs", type=int, default=512, help="Anchor batch size")
    ap.add_argument("--opt", choices=("adamw", "muon"), default="adamw", help="Optimizer")
    ap.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    ap.add_argument("--min-lr-ratio", type=float, default=0.2, help="Cosine decay tail ratio")
    ap.add_argument("--wd", type=float, default=0.01, help="Weight decay")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Global grad norm clip")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay (0 = disabled)")
    ap.add_argument("--snapshot-every", type=int, default=5, help="Add snapshot every N iters")
    ap.add_argument("--max-snapshots", type=int, default=8, help="Max snapshots kept in pool")
    ap.add_argument("--eval-every", type=int, default=5, help="Run fast eval every N iters")
    ap.add_argument("--eval-puzzles", type=int, default=1000, help="Puzzles for periodic eval")
    ap.add_argument(
        "--eval-pairs", type=int, default=100, help="Held-out start pairs for greedy H2H vs ref"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the fixed-shape training forward passes in ppo_update",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.games_per_iter < 2 or args.games_per_iter % 2 != 0:
        raise ValueError("--games-per-iter must be an even integer >= 2")
    if args.exiter_k not in (0,) and args.exiter_k < 2:
        raise ValueError("--exiter-k must be 0 (disabled) or >= 2")
    if args.puct_nodes not in (0,) and args.puct_nodes < 2:
        raise ValueError("--puct-nodes must be 0 (disabled) or >= 2")
    if args.exiter_k >= 2 and args.puct_nodes >= 2:
        raise ValueError("choose at most one of --exiter-k or --puct-nodes")
    has_exiter_source = (args.exiter_k >= 2) or (args.puct_nodes >= 2)
    if has_exiter_source and args.exiter_coef <= 0.0:
        raise ValueError("--exiter-k / --puct-nodes requires --exiter-coef > 0")
    if args.exiter_coef > 0.0 and not has_exiter_source:
        raise ValueError("--exiter-coef > 0 requires --exiter-k >= 2 or --puct-nodes >= 2")
    if args.ppo_coef <= 0.0 and args.exiter_coef <= 0.0:
        raise ValueError("at least one of --ppo-coef or --exiter-coef must be > 0")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    # Parse shard range
    shard_ids: list[int] = []
    for part in args.start_shards.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            shard_ids.extend(range(int(lo), int(hi) + 1))
        else:
            shard_ids.append(int(part))

    model, init_meta = load_checkpoint(args.init, device)
    if args.ref_init is not None:
        ref_model, _ = load_checkpoint(args.ref_init, device)
        ref_model.eval()
    else:
        ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ema_model = copy.deepcopy(model).eval() if args.ema_decay > 0.0 else None

    opponents = parse_opponents(args.opponents, device=device)
    optimizers = build_optimizers(model, args.opt, args.lr, args.wd, device)

    critic_model: ChessTransformer | None = None
    critic_optimizers: list[torch.optim.Optimizer] | None = None
    eff_val_coef = args.val_coef
    if args.critic == "shared":
        critic_model = None
    elif args.critic == "frozen":
        critic_model = ref_model
        eff_val_coef = 0.0
    elif args.critic == "separate":
        critic_model = copy.deepcopy(ref_model)
        for p in critic_model.parameters():
            p.requires_grad_(True)
        critic_optimizers = build_optimizers(critic_model, "adamw", args.critic_lr, args.wd, device)
        eff_val_coef = 0.0
    else:
        cpath = Path(args.critic)
        if not cpath.exists():
            raise FileNotFoundError(f"critic checkpoint not found: {cpath}")
        critic_model, _ = load_checkpoint(cpath, device)
        critic_model.eval()
        for p in critic_model.parameters():
            p.requires_grad_(False)
        eff_val_coef = 0.0

    start_pool = StartPool(
        args.data,
        max_cp=args.max_cp,
        tactical_frac=args.tactical_frac,
        tactical_min_gap=args.tactical_min_gap,
        tactical_max_cp=args.tactical_max_cp,
        shards=shard_ids,
        seed=args.seed,
    )
    # Fixed held-out starts from valid.bin for periodic deterministic greedy H2H vs ref
    valid_path = args.data / "valid.bin"
    val_recs = np.memmap(valid_path, dtype=RECORD_DTYPE, mode="r")
    ok_val = np.flatnonzero(np.abs(val_recs["cps"][:, 0].astype(np.int32)) <= args.max_cp)
    eval_rng = np.random.default_rng(args.seed + 99991)
    eval_starts: list[chess.Board] = []
    for r in eval_rng.permutation(ok_val):
        b = record_board(val_recs[r]["board"], int(val_recs[r]["flags"]))
        if rules.outcome(b) is None and b.is_valid():
            eval_starts.append(b)
            if len(eval_starts) >= args.eval_pairs:
                break

    puzzles = load_puzzles(DEFAULT_PUZZLES, limit=args.eval_puzzles)

    anchor_iter = None
    if args.anchor_coef > 0.0:
        if args.labels is not None:
            ashards, _ashard_ids, _ = open_labelled(args.data, args.labels)
        else:
            ashards, _ = open_shards(args.data)

        def _cycle_anchor():
            arng = np.random.default_rng(args.seed + 17)
            while True:
                yield from iter_shard_batches(ashards, args.anchor_bs, arng, shards_per_group=2)

        anchor_iter = _cycle_anchor()

    # Snapshot ring buffer (stored on CPU to keep VRAM flat)
    snapshot_states: list[dict[str, torch.Tensor]] = []
    snapshot_model: ChessTransformer | None = None
    if any(e.kind == "snapshots" for e in opponents):
        snapshot_model = copy.deepcopy(ref_model).eval()
        for p in snapshot_model.parameters():
            p.requires_grad_(False)

    exiter_val_model: ChessTransformer | None = None
    if args.exiter_k >= 2:
        if args.exiter_val == "actor":
            exiter_val_model = model
        elif args.exiter_val == "ref":
            exiter_val_model = ref_model
        else:
            exiter_val_model = critic_model if critic_model is not None else model

    if args.puct_nodes >= 2:
        ex_cfg_str = (
            f" puct=n{args.puct_nodes}*{args.exiter_coef}"
            f"(c={args.puct_cpuct},vt={args.puct_visit_temp},dir={args.puct_dirichlet_eps})"
        )
    elif args.exiter_k >= 2:
        ex_cfg_str = (
            f" exiter=k{args.exiter_k}*{args.exiter_coef}"
            f"(tau={args.exiter_tau},a={args.exiter_alpha},v={args.exiter_val})"
        )
    else:
        ex_cfg_str = ""
    vh_cfg_str = (
        f" vh={args.val_head_coef}(ref={args.val_head_ref_mix})"
        if args.val_head_coef > 0.0
        else ""
    )
    qh_cfg_str = (
        f" qh={args.q_head_coef}(ref={args.q_head_ref_mix})"
        if args.q_head_coef > 0.0 and model.cfg.use_q_head
        else ""
    )
    tac_cfg_str = (
        f" (tac={args.tactical_frac:.0%}, {start_pool.n_tactical:,} pool)"
        if args.tactical_frac > 0.0
        else ""
    )
    train_model: torch.nn.Module | None = None
    train_critic: torch.nn.Module | None = None
    if args.compile and device.type == "cuda":
        train_model = torch.compile(model)
        if critic_model is not None and critic_optimizers is not None:
            train_critic = torch.compile(critic_model)

    print(
        f"rl_selfplay {args.name}: init={args.init.name} "
        f"({count_params(model, inference_only=True):,} inf params) | "
        f"opponents={[(e.name, round(e.weight, 2)) for e in opponents]} | "
        f"starts={start_pool.n_balanced:,}{tac_cfg_str} | "
        f"iters={args.iters} x {args.games_per_iter}g | "
        f"temp={args.temp} opp_temp={args.opp_temp} lr={args.lr} "
        f"critic={args.critic} ppo={args.ppo_coef} kl={args.kl_coef} "
        f"val={eff_val_coef} anc={args.anchor_coef}{ex_cfg_str}{vh_cfg_str}{qh_cfg_str}",
        flush=True,
    )

    # Baseline eval at iter 0
    sf1_0, vmae_0 = eval_valid_slice(ref_model, valid_path, device)
    pz_0 = eval_puzzles_fast(ref_model, puzzles, device)
    eval_qb = args.eval_q_blend if (args.eval_q_blend != 0.0 and model.cfg.use_q_head) else 0.0
    pz_q0 = (
        eval_puzzles_fast(ref_model, puzzles, device, q_blend=eval_qb) if eval_qb != 0.0 else None
    )
    pz_q_hdr = f" pz_q({eval_qb:g})={pz_q0:6.2%}" if pz_q0 is not None else ""
    print(
        f"iter    0/{args.iters:3d} (baseline) | val sf1={sf1_0:6.2%} mae={vmae_0:.4f} | "
        f"pz{len(puzzles)}={pz_0:6.2%}{pz_q_hdr}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed + 1)
    best_score = -1.0
    best_path = MODELS_DIR / f"{args.name}.pt"
    last_path = MODELS_DIR / f"{args.name}-last.pt"
    log_dir = REPO_ROOT / "runs" / "rl" / args.name
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = log_dir / "metrics.jsonl"
    t_start = time.perf_counter()
    total_games = 0
    total_transitions = 0

    for it in range(1, args.iters + 1):
        # Cosine LR schedule
        frac = (it - 1) / max(args.iters - 1, 1)
        lr_mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (
            1.0 + math.cos(math.pi * frac)
        )
        cur_lr = args.lr * lr_mult
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = cur_lr

        # Load a random past snapshot if pool is non-empty
        active_snap = None
        if snapshot_model is not None and snapshot_states:
            chosen = snapshot_states[int(rng.integers(0, len(snapshot_states)))]
            snapshot_model.load_state_dict(chosen)
            active_snap = snapshot_model

        starts = start_pool.sample(args.games_per_iter // 2)
        rb = rollout_games(
            model,
            ref_model,
            opponents,
            active_snap,
            starts,
            device=device,
            temp=args.temp,
            opp_temp=args.opp_temp,
            max_plies=args.max_plies,
            gamma=args.gamma,
            lam=args.lam,
            rng=rng,
            critic_model=critic_model,
            exiter_k=args.exiter_k,
            exiter_val_model=exiter_val_model,
            exiter_tau=args.exiter_tau,
            exiter_alpha=args.exiter_alpha,
            puct_nodes=args.puct_nodes,
            puct_cpuct=args.puct_cpuct,
            puct_visit_temp=args.puct_visit_temp,
            puct_dirichlet_eps=args.puct_dirichlet_eps,
            puct_q_blend=args.puct_q_blend,
            puct_q_top_k=args.puct_q_top_k,
        )
        total_games += int(rb.stats["games"])
        total_transitions += int(rb.stats["steps"])

        t_upd = time.perf_counter()
        upd = ppo_update(
            model,
            ref_model,
            optimizers,
            rb,
            device=device,
            temp=args.temp,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch,
            clip_eps=args.clip_eps,
            kl_coef=args.kl_coef,
            val_coef=eff_val_coef,
            ent_coef=args.ent_coef,
            grad_clip=args.grad_clip,
            ppo_coef=args.ppo_coef,
            exiter_coef=args.exiter_coef,
            val_head_coef=args.val_head_coef,
            val_head_ref_mix=args.val_head_ref_mix,
            q_head_coef=args.q_head_coef,
            q_head_ref_mix=args.q_head_ref_mix,
            ema_model=ema_model,
            ema_decay=args.ema_decay,
            anchor_iter=anchor_iter,
            anchor_coef=args.anchor_coef,
            critic_model=critic_model,
            critic_optimizers=critic_optimizers,
            train_model=train_model,
            train_critic=train_critic,
            rng=rng,
        )
        upd_s = time.perf_counter() - t_upd

        opp_str = " ".join(
            f"{k.removeprefix('score_')}={v:.1%}"
            for k, v in sorted(rb.stats.items())
            if k.startswith("score_")
        )
        extra_str = ""
        if args.exiter_k >= 2 or args.puct_nodes >= 2:
            extra_str += (
                f" ex={upd['exiter_loss']:.4f}(flip={rb.stats['ex_flip_rate']:.0%},"
                f"dQ={rb.stats['ex_dq']:+.3f})"
            )
        if args.val_head_coef > 0.0:
            extra_str += f" vh={upd['vh_loss']:.3f}"
        if args.q_head_coef > 0.0 and model.cfg.use_q_head:
            extra_str += f" qh={upd['qh_loss']:.3f}"
        elapsed_m = (time.perf_counter() - t_start) / 60.0
        print(
            f"iter {it:4d}/{args.iters:3d} ({total_games:6d}g {total_transitions/1e6:5.2f}M tr) "
            f"lr={cur_lr:.1e} | pg={upd['pg_loss']:+.4f}{extra_str} vl={upd['val_loss']:.3f} "
            f"kl={upd['kl']:.4f} ent={upd['ent']:.2f} clip={upd['clip_frac']:.2f} "
            f"ply={rb.stats['avg_plies']:.0f} mate={rb.stats['mate_rate']:.0%} "
            f"[{opp_str}] ({rb.stats['moves_per_s']:.0f} mv/s, "
            f"r={rb.stats['rollout_s']:.1f}s u={upd_s:.1f}s, {elapsed_m:.1f}m)",
            flush=True,
        )

        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(
                json.dumps(
                    {
                        "iter": it,
                        "total_games": total_games,
                        "total_transitions": total_transitions,
                        "lr": cur_lr,
                        **rb.stats,
                        **upd,
                    }
                )
                + "\n"
            )

        # Update snapshot pool
        if snapshot_model is not None and (it % args.snapshot_every == 0):
            src = ema_model if ema_model is not None else model
            sd_cpu = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
            snapshot_states.append(sd_cpu)
            if len(snapshot_states) > args.max_snapshots:
                snapshot_states.pop(0)

        # Periodic evaluation
        if it % args.eval_every == 0 or it == args.iters:
            eval_m = ema_model if ema_model is not None else model
            g_score, gw, gd, gl = eval_greedy_vs_ref(
                eval_m, ref_model, eval_starts, device, args.max_plies
            )
            sf1, vmae = eval_valid_slice(eval_m, valid_path, device)
            pz = eval_puzzles_fast(eval_m, puzzles, device)
            pz_q = (
                eval_puzzles_fast(eval_m, puzzles, device, q_blend=eval_qb)
                if eval_qb != 0.0
                else None
            )
            pz_q_str = (
                f" | pz_q={pz_q:6.2%} ({pz_q - pz_q0:+6.2%})"
                if (pz_q is not None and pz_q0 is not None)
                else ""
            )
            elo_diff = (
                -400.0 * math.log10(1.0 / min(max(g_score, 1e-4), 1 - 1e-4) - 1.0)
                if 0.0 < g_score < 1.0
                else (400.0 if g_score >= 1.0 else -400.0)
            )
            print(
                f"  [eval it={it}] greedy_vs_ref={g_score:6.2%} "
                f"(+{gw} ={gd} -{gl}, {elo_diff:+5.1f} Elo) | "
                f"val sf1={sf1:6.2%} mae={vmae:.4f} | "
                f"pz{len(puzzles)}={pz:6.2%} ({pz - pz_0:+6.2%}){pz_q_str}",
                flush=True,
            )
            meta = {
                "name": args.name,
                "init": str(args.init),
                "iter": it,
                "total_games": total_games,
                "total_transitions": total_transitions,
                "greedy_vs_ref": g_score,
                "elo_vs_ref": elo_diff,
                "val_sf1": sf1,
                "val_mae": vmae,
                f"pz{len(puzzles)}": pz,
                "rl_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "parent_meta": init_meta,
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "iter": it,
                            "eval": True,
                            "greedy_vs_ref": g_score,
                            "elo_vs_ref": elo_diff,
                            "gw": gw,
                            "gd": gd,
                            "gl": gl,
                            "val_sf1": sf1,
                            "val_mae": vmae,
                            f"pz{len(puzzles)}": pz,
                            **({f"pz{len(puzzles)}_q": pz_q} if pz_q is not None else {}),
                        }
                    )
                    + "\n"
                )
            save_checkpoint(eval_m, last_path, **meta)
            if g_score > best_score:
                best_score = g_score
                save_checkpoint(eval_m, best_path, **meta)
                print(f"  -> saved new best ({g_score:.2%}) -> {best_path}", flush=True)

    print(f"done: best={best_path} (greedy_vs_ref={best_score:.2%}), last={last_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

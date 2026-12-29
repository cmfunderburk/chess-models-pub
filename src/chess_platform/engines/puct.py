"""GPU-batched shallow PUCT search for `ChessTransformer` inference and Expert Iteration.

Designed around two workloads with one shared implementation:
1. **Single-board inference (`B = 1`, `nodes = 16..64`):** Uses small virtual-loss leaf
   batches (`batch_leaves_per_tree = 4`) so GPU occupancy stays high on a single game.
2. **Batched RL Expert Iteration (`B = 128..512`, `nodes = 16..32`):** Runs `B` independent
   trees in lockstep (`batch_leaves_per_tree = 1`), evaluating all `B` leaves per simulation
   in a single forward pass with zero virtual-loss distortion, and returning normalized visit
   distributions as policy improvement targets (`RolloutBatch.target_probs`).

All values are mover-POV expected scores in `[0, 1]` (using `expected_score_warped` when
enabled to resolve endgame win-probability plateaus), with exact terminal adjudication via
`rules.outcome` (checkmate, stalemate, insufficient material, repetition, 50-move rule).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import chess
import numpy as np
import torch

from .. import rules
from ..nn.moves import legal_moves_encoded, pack_board
from ..nn.transformer import ChessTransformer
from .transformer_bot import blend_q_logits


@dataclass
class PuctResult:
    """Search output for one root board."""

    moves: list[chess.Move]
    move_idx: np.ndarray  # int64[L] encoded move indices in 0..4167
    priors: np.ndarray  # float32[L] root policy prior
    visits: np.ndarray  # int32[L] simulation visits per legal move
    q_values: np.ndarray  # float32[L] mean mover-POV value per move (root_value if unvisited)
    root_value: float  # root NN expected score in [0, 1]
    target_probs: np.ndarray  # float32[L] normalized visit distribution (policy target)
    best_slot: int  # index of chosen best move in `moves`

    @property
    def best_move(self) -> chess.Move:
        return self.moves[self.best_slot]


class _Node:
    __slots__ = (
        "moves",
        "move_idx",
        "priors",
        "n",
        "w",
        "children",
        "term_val",
        "total_n",
        "root_val",
    )

    def __init__(
        self,
        moves: list[chess.Move],
        move_idx: np.ndarray,
        priors: np.ndarray,
        root_val: float,
    ) -> None:
        n_leg = len(moves)
        self.moves = moves
        self.move_idx = move_idx
        self.priors = priors
        self.n = np.zeros(n_leg, dtype=np.int32)
        self.w = np.zeros(n_leg, dtype=np.float64)
        self.children: list[_Node | None] = [None] * n_leg
        self.term_val = np.full(n_leg, np.nan, dtype=np.float32)
        self.total_n = 0
        self.root_val = float(root_val)

    def select_slot(self, c_puct: float, fpu_reduction: float) -> int:
        fpu = min(max(self.root_val - fpu_reduction, 0.05), 0.95)
        n_f = self.n.astype(np.float64)
        q = np.where(self.n > 0, self.w / np.maximum(n_f, 1.0), fpu)
        sqrt_n = math.sqrt(max(1, self.total_n))
        u = c_puct * self.priors.astype(np.float64) * (sqrt_n / (1.0 + n_f))
        return int(np.argmax(q + u))


def _softmax_legal(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64)
    if temp != 1.0 and temp > 0.0:
        z = z / temp
    z = z - float(z.max())
    p = np.exp(z)
    p /= float(p.sum())
    return p.astype(np.float32)


@torch.inference_mode()
def _eval_packed_batch(
    model: ChessTransformer,
    boards_u8: list[np.ndarray],
    flags_u8: list[int],
    device: torch.device,
    *,
    loops: int | None = None,
    bf16: bool = True,
    with_q: bool = False,
    warped_val: bool = True,
    max_bs: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Batched NN eval returning `(pol_logits [N, 4168], vals [N], q_logits_or_None)`."""
    n = len(flags_u8)
    if n == 0:
        return (
            np.zeros((0, 4168), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros((0, 4168), dtype=np.float32) if with_q else None,
        )
    use_bf16 = bf16 and device.type == "cuda"
    use_q = with_q and model.cfg.use_q_head
    pol_out = np.empty((n, 4168), dtype=np.float32)
    val_out = np.empty(n, dtype=np.float32)
    q_out = np.empty((n, 4168), dtype=np.float32) if use_q else None

    b_all = np.stack(boards_u8, axis=0)
    f_all = np.array(flags_u8, dtype=np.uint8)
    for i0 in range(0, n, max_bs):
        i1 = min(i0 + max_bs, n)
        b_t = torch.from_numpy(np.ascontiguousarray(b_all[i0:i1])).to(
            device, non_blocking=use_bf16
        )
        f_t = torch.from_numpy(np.ascontiguousarray(f_all[i0:i1])).to(
            device, non_blocking=use_bf16
        )
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if use_q:
                pol, val_logits, aux = model(b_t, f_t, return_aux=True, loops=loops)
                q_t = aux["q"]
            else:
                pol, val_logits = model(b_t, f_t, loops=loops)
                q_t = None
        val_t = (
            model.expected_score_warped(val_logits)
            if warped_val
            else model.expected_value(val_logits)
        )
        pol_out[i0:i1] = pol.float().cpu().numpy()
        val_out[i0:i1] = val_t.float().cpu().numpy()
        if q_out is not None and q_t is not None:
            q_out[i0:i1] = q_t.float().cpu().numpy()
    return pol_out, val_out, q_out


def _backup(path: list[tuple[_Node, int]], leaf_val_mover: float) -> None:
    """Backpropagate a leaf value (from the leaf mover's perspective) up `path`."""
    # The last edge in `path` was played by `parent` to reach `leaf`, so parent's POV is 1 - leaf.
    v = 1.0 - float(leaf_val_mover)
    for node, slot in reversed(path):
        node.n[slot] += 1
        node.w[slot] += v
        node.total_n += 1
        v = 1.0 - v


def _apply_virtual_loss(path: list[tuple[_Node, int]]) -> None:
    for node, slot in path:
        node.n[slot] += 1
        node.total_n += 1


def _revert_virtual_loss(path: list[tuple[_Node, int]]) -> None:
    for node, slot in path:
        node.n[slot] -= 1
        node.total_n -= 1


def _build_node(
    board: chess.Board,
    pol_row: np.ndarray,
    val: float,
    q_row: np.ndarray | None,
    *,
    q_blend: float,
    q_top_k: int,
    policy_temp: float,
) -> _Node:
    moves, idx = legal_moves_encoded(board)
    logits = pol_row[idx]
    if q_row is not None and q_blend != 0.0:
        logits = blend_q_logits(logits, q_row[idx], q_blend, q_top_k)
    priors = _softmax_legal(logits, temp=policy_temp)
    return _Node(
        moves=moves,
        move_idx=idx.astype(np.int64, copy=False),
        priors=priors,
        root_val=val,
    )


EvalBatchFn = Callable[
    [list[chess.Board]],
    list[tuple[list[chess.Move], np.ndarray, np.ndarray, float]],
]


def batched_puct_search_fn(
    boards: list[chess.Board],
    eval_fn: EvalBatchFn,
    *,
    nodes: int = 16,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.10,
    policy_temp: float = 1.0,
    visit_temp: float = 1.0,
    dirichlet_alpha: float = 0.0,
    dirichlet_eps: float = 0.0,
    batch_leaves_per_tree: int = 1,
    time_limit_s: float | None = None,
    keep_history: bool = False,
    rng: np.random.Generator | None = None,
) -> list[PuctResult]:
    """Generic GPU-batched PUCT search using any batched `(moves, move_idx, logits, val)` evaluator.

    `nodes` caps total NN evaluations per tree (1 root + `nodes - 1` simulations).
    When `time_limit_s` is set (`> 0`), simulations stop once wall-clock time reaches
    `time_limit_s` (still respecting `nodes` as an upper cap when `nodes > 0`).
    """
    if time_limit_s is None and nodes < 1:
        raise ValueError(f"nodes must be >= 1 when time_limit_s is None, got {nodes}")
    if time_limit_s is not None and time_limit_s <= 0.0:
        raise ValueError(f"time_limit_s must be > 0, got {time_limit_s}")
    if batch_leaves_per_tree < 1:
        raise ValueError(f"batch_leaves_per_tree must be >= 1, got {batch_leaves_per_tree}")
    if not boards:
        return []

    t_start = time.perf_counter()
    deadline = (t_start + time_limit_s) if time_limit_s is not None else None
    local_rng = rng if rng is not None else np.random.default_rng(0)

    # 1. Expand all roots in one batched forward pass
    work_boards = [b.copy(stack=True) for b in boards]
    root_evals = eval_fn(work_boards)

    roots: list[_Node] = []
    for moves, move_idx, logits, val in root_evals:
        priors = _softmax_legal(logits, temp=policy_temp)
        node = _Node(
            moves=moves,
            move_idx=np.asarray(move_idx, dtype=np.int64),
            priors=priors,
            root_val=float(val),
        )
        if dirichlet_eps > 0.0 and dirichlet_alpha > 0.0 and len(node.moves) > 1:
            noise = local_rng.dirichlet(np.full(len(node.moves), dirichlet_alpha))
            node.priors = (
                (1.0 - dirichlet_eps) * node.priors + dirichlet_eps * noise.astype(np.float32)
            )
            node.priors /= float(node.priors.sum())
        roots.append(node)

    # 2. Run simulations in batched waves
    sim_cap = (nodes - 1) if nodes > 0 else 10**9
    sims_remaining = [max(0, sim_cap) if len(r.moves) > 1 else 0 for r in roots]

    while any(s > 0 for s in sims_remaining):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        pending_paths: list[list[tuple[_Node, int]]] = []
        pending_boards: list[chess.Board] = []
        vl_paths: list[list[tuple[_Node, int]]] = []

        for ti, root in enumerate(roots):
            rem = sims_remaining[ti]
            if rem <= 0:
                continue
            k_waves = min(batch_leaves_per_tree, rem)
            seen_edges: set[tuple[int, int]] = set()
            for _ in range(k_waves):
                b = work_boards[ti]
                node = root
                path: list[tuple[_Node, int]] = []
                pushes = 0
                terminal_resolved = False
                collided = False

                while True:
                    slot = node.select_slot(c_puct, fpu_reduction)
                    path.append((node, slot))
                    mv = node.moves[slot]
                    b.push(mv)
                    pushes += 1

                    tv = node.term_val[slot]
                    if not np.isnan(tv):
                        _backup(path, 1.0 - float(tv))
                        terminal_resolved = True
                        break

                    child = node.children[slot]
                    if child is not None:
                        node = child
                        continue

                    out = rules.outcome(b)
                    if out is not None:
                        mover = not b.turn
                        if out.winner is None:
                            t_score = 0.5
                        else:
                            t_score = 1.0 if out.winner == mover else 0.0
                        node.term_val[slot] = np.float32(t_score)
                        _backup(path, 1.0 - t_score)
                        terminal_resolved = True
                        break

                    edge_key = (id(node), slot)
                    if edge_key in seen_edges:
                        # Duplicate leaf within same virtual-loss wave: stop collecting this
                        # wave without burning simulation budget so queued leaves evaluate first.
                        collided = True
                        break
                    seen_edges.add(edge_key)
                    pending_paths.append(path)
                    pending_boards.append(b.copy(stack=8 if keep_history else False))
                    if k_waves > 1:
                        _apply_virtual_loss(path)
                        vl_paths.append(path)
                    break

                for _ in range(pushes):
                    b.pop()

                if collided:
                    break
                sims_remaining[ti] -= 1
                if terminal_resolved and sims_remaining[ti] <= 0:
                    break

        if vl_paths:
            for pth in vl_paths:
                _revert_virtual_loss(pth)

        if pending_paths:
            leaf_evals = eval_fn(pending_boards)
            for path, (moves, move_idx, logits, val) in zip(
                pending_paths, leaf_evals, strict=True
            ):
                parent, slot = path[-1]
                child_node = _Node(
                    moves=moves,
                    move_idx=np.asarray(move_idx, dtype=np.int64),
                    priors=_softmax_legal(logits, temp=policy_temp),
                    root_val=float(val),
                )
                parent.children[slot] = child_node
                _backup(path, float(val))

    # 3. Package results
    results: list[PuctResult] = []
    for root in roots:
        visits = root.n.copy()
        q_vals = np.where(
            visits > 0,
            (root.w / np.maximum(visits, 1)).astype(np.float32),
            np.float32(root.root_val),
        )
        proven_mates = np.flatnonzero(root.term_val >= 0.999)
        if len(proven_mates) > 0:
            best_slot = int(proven_mates[0])
            target = np.zeros(len(root.moves), dtype=np.float32)
            target[best_slot] = 1.0
        elif int(visits.sum()) > 0:
            order_keys = (
                visits.astype(np.float64) * 1e6
                + q_vals.astype(np.float64) * 1e3
                + root.priors.astype(np.float64)
            )
            best_slot = int(np.argmax(order_keys))
            if visit_temp <= 0.0:
                target = np.zeros(len(root.moves), dtype=np.float32)
                target[best_slot] = 1.0
            elif visit_temp == 1.0:
                target = (visits / float(visits.sum())).astype(np.float32)
            else:
                v_pow = np.power(visits.astype(np.float64), 1.0 / visit_temp)
                target = (v_pow / float(v_pow.sum())).astype(np.float32)
        else:
            best_slot = int(np.argmax(root.priors))
            target = root.priors.copy()

        results.append(
            PuctResult(
                moves=root.moves,
                move_idx=root.move_idx,
                priors=root.priors,
                visits=visits,
                q_values=q_vals,
                root_value=root.root_val,
                target_probs=target,
                best_slot=best_slot,
            )
        )
    return results


def batched_puct_search(
    boards: list[chess.Board],
    model: ChessTransformer,
    device: torch.device,
    *,
    nodes: int = 16,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.10,
    q_blend: float = 0.0,
    q_top_k: int = 0,
    warped_val: bool = True,
    policy_temp: float = 1.0,
    visit_temp: float = 1.0,
    dirichlet_alpha: float = 0.0,
    dirichlet_eps: float = 0.0,
    loops: int | None = None,
    bf16: bool = True,
    batch_leaves_per_tree: int = 1,
    time_limit_s: float | None = None,
    pad_batch: int = 0,
    rng: np.random.Generator | None = None,
) -> list[PuctResult]:
    """Run shallow PUCT across `boards` in batched GPU passes.

    `nodes` is the total number of NN evaluations per tree (1 root eval + `nodes - 1`
    simulations). Terminal child moves are resolved immediately without an NN call.
    """
    model.eval()
    raw_model = getattr(model, "_orig_mod", model)
    use_q = q_blend != 0.0 and raw_model.cfg.use_q_head

    def _eval_fn(
        batch_boards: list[chess.Board],
    ) -> list[tuple[list[chess.Move], np.ndarray, np.ndarray, float]]:
        n_real = len(batch_boards)
        pb_list: list[np.ndarray] = []
        pf_list: list[int] = []
        for b in batch_boards:
            pb, pf = pack_board(b)
            pb_list.append(np.frombuffer(pb, dtype=np.uint8).copy())
            pf_list.append(pf)
        if pad_batch > 1 and 1 < n_real < pad_batch:
            for _ in range(pad_batch - n_real):
                pb_list.append(pb_list[-1])
                pf_list.append(pf_list[-1])
        pol_all, val_all, q_all = _eval_packed_batch(
            model,
            pb_list,
            pf_list,
            device,
            loops=loops,
            bf16=bf16,
            with_q=use_q,
            warped_val=warped_val,
        )
        out = []
        for i in range(n_real):
            moves, idx = legal_moves_encoded(batch_boards[i])
            logits = pol_all[i, idx]
            if q_all is not None and q_blend != 0.0:
                logits = blend_q_logits(logits, q_all[i, idx], q_blend, q_top_k)
            out.append((moves, idx, logits, float(val_all[i])))
        return out

    return batched_puct_search_fn(
        boards,
        _eval_fn,
        nodes=nodes,
        c_puct=c_puct,
        fpu_reduction=fpu_reduction,
        policy_temp=policy_temp,
        visit_temp=visit_temp,
        dirichlet_alpha=dirichlet_alpha,
        dirichlet_eps=dirichlet_eps,
        batch_leaves_per_tree=batch_leaves_per_tree,
        time_limit_s=time_limit_s,
        keep_history=False,
        rng=rng,
    )

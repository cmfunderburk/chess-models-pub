"""Train a 64-square Chess Policy + Value Transformer on packed Lichess Eval DB shards.

    uv run python -m chess_platform.train.train_transformer tx-1m \\
        --data data/datasets/eval-d20 --preset 1m --epochs 2

Multi-task loss:
- Policy: MultiPV-weighted cross-entropy over Stockfish's top moves (reduces to standard
  1-hot CE on single-PV rows; sharp `--multipv-tau` puts ~100% weight on uniquely winning
  moves while sharing mass across genuinely equal moves).
- Value: HL-Gauss categorical cross-entropy over 64 win-probability bins.
- Reply (auxiliary, training only): cross-entropy on the opponent's best reply `line[1]`.

With `--labels` (a teacher label directory from `train/bt4_labels.py`), training uses only
the labelled shards, and the policy and value targets can mix in the teacher's:
- `--teacher-policy a`: policy loss = (1 - a) * Stockfish loss + a * soft CE against the
  teacher's top-K moves (their probabilities renormalised to sum to 1).
- `--teacher-value b`: the value target's win probability = (1 - b) * Stockfish's + b * the
  teacher's expected score W + D/2.
The best checkpoint is chosen by the same mix of validation policy losses (`val_sel_loss`).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import signal
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import DATASETS_DIR, DEFAULT_PUZZLES, MODELS_DIR, REPO_ROOT
from ..eval.puzzles import evaluate_puzzles, load_puzzles
from ..nn.moves import NO_MOVE, legal_moves_encoded, pack_board
from ..nn.transformer import (
    ChessTransformer,
    TransformerConfig,
    count_params,
    hl_gauss_target,
    load_checkpoint,
    save_checkpoint,
)
from .bt4_labels import open_labelled
from .data import WP_K
from .eval_db import open_shards

PRESETS: dict[str, TransformerConfig] = {
    # ~544k params: 4 unique 8H blocks looped 3x (= 12 effective layers)
    "500k-loop": TransformerConfig(
        d_model=128, n_layers=4, n_loops=3, n_heads=8, d_ff=144, d_pol=64
    ),
    # ~544k params, same 4 unique 8H blocks and 12 effective layers as 500k-loop, laid out
    # Prelude-Core-Coda: 1 prelude + 2-block core x 5 loops + 1 coda, additive recall
    "500k-pcc": TransformerConfig(
        d_model=128,
        n_prelude=1,
        n_layers=2,
        n_loops=5,
        n_coda=1,
        recall="add",
        n_heads=8,
        d_ff=144,
        d_pol=64,
    ),
    # ~1.04M params: 7 layers x d=128, 4 heads (head_dim=32), SwiGLU d_ff=192
    "1m": TransformerConfig(d_model=128, n_layers=7, n_heads=4, d_ff=192, d_pol=64),
    # ~1.03M params: deeper/slimmer 8 layers x d=128, d_ff=144
    "1m-deep": TransformerConfig(d_model=128, n_layers=8, n_heads=4, d_ff=144, d_pol=64),
    # ~1.02M params: 10 layers x d=96, 3 heads (head_dim=32), SwiGLU d_ff=208
    "1m-10l": TransformerConfig(d_model=96, n_layers=10, n_heads=3, d_ff=208, d_pol=64),
    # ~1.06M params: 6 layers x d=128 with Lc0-style Smolgen dynamic attention bias
    "1m-smolgen": TransformerConfig(
        d_model=128,
        n_layers=6,
        n_heads=4,
        d_ff=160,
        d_pol=64,
        smolgen_dim=32,
        smolgen_compress=8,
        smolgen_gen=24,
    ),
    # ~2.0M params: 8 layers x d=160, 5 heads (head_dim=32), d_ff=256
    "2m": TransformerConfig(d_model=160, n_layers=8, n_heads=5, d_ff=256, d_pol=64),
    # ~3.6M params: 10 layers x d=192, 6 heads (head_dim=32), d_ff=320
    "3.5m": TransformerConfig(d_model=192, n_layers=10, n_heads=6, d_ff=320, d_pol=64),
    # ~9.4M params: 14 layers x d=256, 16 heads (head_dim=16), d_ff=512 (DeepMind 9M match)
    "9m": TransformerConfig(d_model=256, n_layers=14, n_heads=16, d_ff=512, d_pol=128),
}


def parse_schedule(text: str) -> tuple[int, ...]:
    """Parse '0,1,2-5*2,6,7' into block indices: 'a-b' is inclusive, '*k' repeats the item.

    The whole string may also carry one outer repeat: '(0,1,2-5*2,6,7)*2'.
    """
    text = text.replace(" ", "")
    outer = 1
    if text.startswith("("):
        body, _, rest = text[1:].partition(")")
        outer = int(rest.removeprefix("*")) if rest else 1
        text = body
    out: list[int] = []
    for item in text.split(","):
        rng, _, rep = item.partition("*")
        lo, _, hi = rng.partition("-")
        out.extend(list(range(int(lo), int(hi or lo) + 1)) * int(rep or 1))
    return tuple(out) * outer


def _decays(name: str, p: torch.Tensor) -> bool:
    """Weight decay for matrices; not embeddings, position biases or relax_ norm/bias deltas."""
    if "relax_" in name:
        return "relax_lora" in name
    return p.ndim >= 2 and "emb" not in name and "rel_bias" not in name


def param_groups(model: torch.nn.Module, wd: float) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _decays(name, p):
            decay.append(p)
        else:
            no_decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def build_optimizers(
    model: torch.nn.Module,
    opt_name: str,
    lr: float,
    wd: float,
    device: torch.device,
) -> list[torch.optim.Optimizer]:
    """Return list of optimizers (single AdamW, or Muon on 2D block weights + AdamW on rest)."""
    fused = device.type == "cuda"
    if opt_name == "adamw":
        return [
            torch.optim.AdamW(
                param_groups(model, wd), lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused
            )
        ]
    if opt_name == "muon":
        muon_params, adam_decay, adam_no_decay = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_hidden_2d = (
                p.ndim == 2
                and name.startswith(
                    ("prelude.", "blocks.", "coda.", "smolgen_out.", "recall_adapter.")
                )
                and "rel_bias" not in name
                and "relax_" not in name  # low-rank / per-visit deltas stay on AdamW
            )
            if is_hidden_2d:
                muon_params.append(p)
            elif _decays(name, p):
                adam_decay.append(p)
            else:
                adam_no_decay.append(p)
        opts: list[torch.optim.Optimizer] = []
        if muon_params:
            opts.append(
                torch.optim.Muon(
                    muon_params,
                    lr=lr,
                    weight_decay=wd,
                    momentum=0.95,
                    nesterov=True,
                    adjust_lr_fn="match_rms_adamw",
                )
            )
        adam_groups = [
            g
            for g in (
                {"params": adam_decay, "weight_decay": wd},
                {"params": adam_no_decay, "weight_decay": 0.0},
            )
            if g["params"]
        ]
        if adam_groups:
            opts.append(
                torch.optim.AdamW(adam_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)
            )
        return opts
    raise ValueError(f"unknown optimizer {opt_name!r}; expected 'adamw' or 'muon'")


def compute_losses(
    model: ChessTransformer,
    board: torch.Tensor,
    flags: torch.Tensor,
    moves: torch.Tensor,
    cps: torch.Tensor,
    reply: torch.Tensor,
    *,
    multipv_tau: float = 0.02,
    value_weight: float = 0.5,
    reply_weight: float = 0.25,
    loops: int | None = None,
    teacher: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    teacher_policy: float = 0.0,
    teacher_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(total_loss, policy_loss, value_loss, reply_loss)` for one batch.

    `teacher` is `(t_moves, t_probs, t_wdl)` from `_teacher_tensors`, mixed in with weights
    `teacher_policy` and `teacher_value` (see the module docstring)."""
    raw = getattr(model, "_orig_mod", model)
    use_reply = reply_weight > 0.0 and raw.cfg.use_reply_head
    if use_reply:
        pol_logits, val_logits, rep_logits = model(board, flags, return_reply=True, loops=loops)
    else:
        pol_logits, val_logits = model(board, flags, return_reply=False, loops=loops)
        rep_logits = None

    # Policy loss (MultiPV-weighted soft CE, collapsing to 1-hot CE on single-PV rows)
    pol_f = pol_logits.float()
    if multipv_tau > 0.0:
        log_p = F.log_softmax(pol_f, dim=-1)
        valid_mv = moves != NO_MOVE
        safe_mv = torch.where(valid_mv, moves, torch.zeros_like(moves))
        wp_all = torch.sigmoid(cps.float() * WP_K)
        diff = (wp_all - wp_all[:, :1]) / multipv_tau
        diff = diff.masked_fill(~valid_mv, float("-inf"))
        weights = F.softmax(diff, dim=-1)
        gathered = log_p.gather(dim=-1, index=safe_mv)
        pol_loss = -(weights * gathered).sum(dim=-1).mean()
    else:
        pol_loss = F.cross_entropy(pol_f, moves[:, 0])
    if teacher is not None and teacher_policy > 0.0:
        t_loss = teacher_policy_loss(pol_f, teacher[0], teacher[1])
        pol_loss = (1.0 - teacher_policy) * pol_loss + teacher_policy * t_loss

    # Value loss (HL-Gauss over win probability)
    wp0 = torch.sigmoid(cps[:, 0].float() * WP_K)
    if teacher is not None and teacher_value > 0.0:
        t_wdl = teacher[2]
        wp0 = (1.0 - teacher_value) * wp0 + teacher_value * (t_wdl[:, 0] + 0.5 * t_wdl[:, 1])
    v_target = hl_gauss_target(wp0, num_bins=raw.cfg.value_bins)
    val_loss = -(v_target * F.log_softmax(val_logits.float(), dim=-1)).sum(dim=-1).mean()

    # Auxiliary opponent-reply loss (graph-break free for torch.compile)
    if rep_logits is not None:
        valid_rep = reply < 4096
        safe_rep = torch.where(valid_rep, reply, torch.zeros_like(reply))
        rep_ce = F.cross_entropy(rep_logits.float(), safe_rep, reduction="none")
        valid_f = valid_rep.float()
        rep_loss = (rep_ce * valid_f).sum() / valid_f.sum().clamp_min(1.0)
    else:
        rep_loss = pol_loss.new_zeros(())

    total = pol_loss + value_weight * val_loss + reply_weight * rep_loss
    return total, pol_loss, val_loss, rep_loss


def teacher_policy_loss(
    pol_logits: torch.Tensor, t_moves: torch.Tensor, t_probs: torch.Tensor
) -> torch.Tensor:
    """Soft CE against the teacher's top-K moves, probabilities renormalised over the K."""
    valid = t_moves != NO_MOVE
    w = torch.where(valid, t_probs, torch.zeros_like(t_probs))
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    log_p = F.log_softmax(pol_logits.float(), dim=-1)
    gathered = log_p.gather(-1, torch.where(valid, t_moves, torch.zeros_like(t_moves)))
    return -(w * gathered).sum(dim=-1).mean()


def _teacher_tensors(
    batch: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """(t_moves int64, t_probs f32, t_wdl f32) from a labelled batch, or None if unlabelled."""
    if batch.dtype.names is None or "t_moves" not in batch.dtype.names:
        return None
    nb = device.type == "cuda"
    return (
        torch.from_numpy(np.ascontiguousarray(batch["t_moves"]).astype(np.int64)).to(
            device, non_blocking=nb
        ),
        torch.from_numpy(np.ascontiguousarray(batch["t_probs"]).astype(np.float32)).to(
            device, non_blocking=nb
        ),
        torch.from_numpy(np.ascontiguousarray(batch["t_wdl"]).astype(np.float32)).to(
            device, non_blocking=nb
        ),
    )


def _to_tensors(
    batch: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nb = device.type == "cuda"
    board = torch.from_numpy(np.ascontiguousarray(batch["board"])).to(device, non_blocking=nb)
    flags = torch.from_numpy(np.ascontiguousarray(batch["flags"])).to(device, non_blocking=nb)
    moves = torch.from_numpy(np.ascontiguousarray(batch["moves"]).astype(np.int64)).to(
        device, non_blocking=nb
    )
    cps = torch.from_numpy(np.ascontiguousarray(batch["cps"]).astype(np.float32)).to(
        device, non_blocking=nb
    )
    reply = torch.from_numpy(np.ascontiguousarray(batch["reply"]).astype(np.int64)).to(
        device, non_blocking=nb
    )
    return board, flags, moves, cps, reply


def iter_shard_batches(
    shards: list[np.memmap],
    bs: int,
    rng: np.random.Generator,
    shards_per_group: int = 4,
    skip: int = 0,
) -> Iterator[np.ndarray]:
    """Iterate one pass over all shards in shuffled groups, yielding contiguous `[bs]` batches.

    `skip` drops the pass's first `skip` batches (to resume mid-pass). Skipped groups are not
    read from disk, but their permutations are still drawn, so `rng` advances exactly as in an
    unskipped pass and the remaining batches are identical.
    """
    order = rng.permutation(len(shards))
    for g in range(0, len(order), shards_per_group):
        group_ids = order[g : g + shards_per_group]
        n = sum(len(shards[i]) for i in group_ids)
        n_batches = n // bs if n >= bs else int(n > 0)
        if skip >= n_batches:
            rng.permutation(n)
            skip -= n_batches
            continue
        buf = np.concatenate([np.array(shards[i], copy=True) for i in group_ids])
        perm = rng.permutation(len(buf))
        n_full = (len(buf) // bs) * bs
        if n_full == 0:
            if len(buf) > 0:
                yield buf[perm]
        else:
            for i in range(skip * bs, n_full, bs):
                yield buf[perm[i : i + bs]]
        skip = 0


@torch.inference_mode()
def evaluate_valid(
    model: ChessTransformer,
    valid: np.ndarray,
    device: torch.device,
    *,
    bs: int = 1024,
    multipv_tau: float = 0.02,
    value_weight: float = 0.5,
    reply_weight: float = 0.25,
    teacher_policy: float = 0.0,
) -> dict[str, float]:
    """Validation policy top-1/top-3, value win-prob MAE, and losses on `valid`.

    Labelled validation rows add the teacher metrics: `val_t_pol_loss` (soft CE against the
    teacher's top-K), `val_t_top1` (agreement with the teacher's first move) and `val_t_mae`
    (value error against the teacher's expected score). `val_sel_loss` mixes the two policy
    losses with weight `teacher_policy` (it equals `val_pol_loss` when that is 0)."""
    raw = getattr(model, "_orig_mod", model)
    was_training = model.training
    model.eval()
    use_bf16 = device.type == "cuda"

    n = len(valid)
    pol_loss_sum = val_loss_sum = top1_sum = top3_sum = val_mae_sum = 0.0
    t_loss_sum = t_top1_sum = t_mae_sum = 0.0
    labelled = valid.dtype.names is not None and "t_moves" in valid.dtype.names
    for i in range(0, n, bs):
        chunk = valid[i : i + bs]
        m = len(chunk)
        board, flags, moves, cps, reply = _to_tensors(chunk, device)
        teacher = _teacher_tensors(chunk, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pol_logits, val_logits = model(board, flags, return_reply=False)
        pol_f = pol_logits.float()
        pol_loss_sum += float(F.cross_entropy(pol_f, moves[:, 0])) * m

        wp0 = torch.sigmoid(cps[:, 0].float() * WP_K)
        v_target = hl_gauss_target(wp0, num_bins=raw.cfg.value_bins)
        val_loss_sum += (
            float(-(v_target * F.log_softmax(val_logits.float(), dim=-1)).sum(dim=-1).mean()) * m
        )

        pred_wp = raw.expected_value(val_logits)
        val_mae_sum += float((pred_wp - wp0).abs().sum())

        top3 = pol_f.topk(3, dim=-1).indices
        target0 = moves[:, 0:1]
        top1_sum += float((top3[:, :1] == target0).any(dim=-1).sum())
        top3_sum += float((top3 == target0).any(dim=-1).sum())

        if teacher is not None:
            t_moves, t_probs, t_wdl = teacher
            t_loss_sum += float(teacher_policy_loss(pol_f, t_moves, t_probs)) * m
            t_top1_sum += float((top3[:, 0] == t_moves[:, 0]).sum())
            t_mae_sum += float((pred_wp - (t_wdl[:, 0] + 0.5 * t_wdl[:, 1])).abs().sum())

    model.train(was_training)
    if n == 0:
        return {
            "val_pol_loss": 0.0,
            "val_val_loss": 0.0,
            "val_top1": 0.0,
            "val_top3": 0.0,
            "val_mae": 0.0,
            "val_sel_loss": 0.0,
        }
    metrics = {
        "val_pol_loss": pol_loss_sum / n,
        "val_val_loss": val_loss_sum / n,
        "val_top1": top1_sum / n,
        "val_top3": top3_sum / n,
        "val_mae": val_mae_sum / n,
    }
    sel = metrics["val_pol_loss"]
    if labelled:
        metrics |= {
            "val_t_pol_loss": t_loss_sum / n,
            "val_t_top1": t_top1_sum / n,
            "val_t_mae": t_mae_sum / n,
        }
        sel = (1.0 - teacher_policy) * sel + teacher_policy * metrics["val_t_pol_loss"]
    metrics["val_sel_loss"] = sel
    return metrics


@torch.inference_mode()
def quick_puzzle_score(
    model: ChessTransformer,
    device: torch.device,
    puzzles_csv: Path,
    limit: int = 1000,
) -> float:
    """Fast in-process single-pass puzzle check during training (returns solve fraction)."""
    from ..engines.base import BaseEngine, Limits

    raw = getattr(model, "_orig_mod", model)
    was_training = raw.training
    raw.eval()
    use_bf16 = device.type == "cuda"

    class _InlineEngine(BaseEngine):
        name = "inline"

        def choose(self, board, limits: Limits):
            packed, fl = pack_board(board)
            b_t = torch.from_numpy(packed[None]).to(device)
            f_t = torch.tensor([fl], dtype=torch.uint8, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pol_logits, _ = raw(b_t, f_t)
            moves, indices = legal_moves_encoded(board)
            scores = pol_logits[0, indices].float().cpu().numpy()
            return moves[int(np.argmax(scores))]

    puzzles = load_puzzles(puzzles_csv, limit=limit)
    results = evaluate_puzzles(_InlineEngine(), puzzles)
    raw.train(was_training)
    return sum(r.solved for r in results) / len(results) if results else 0.0


def lr_at_step(
    step: int,
    total_steps: int,
    max_lr: float,
    warmup_steps: int,
    min_ratio: float = 0.02,
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def train_model(
    model: ChessTransformer,
    shards: list[np.memmap],
    valid: np.ndarray,
    *,
    epochs: int = 2,
    max_steps: int | None = None,
    bs: int = 2048,
    lr: float = 1.5e-3,
    wd: float = 0.05,
    opt_name: str = "adamw",
    warmup_frac: float = 0.05,
    grad_clip: float = 1.0,
    multipv_tau: float = 0.02,
    value_weight: float = 0.5,
    reply_weight: float = 0.25,
    eval_every: int = 2000,
    puzzle_eval: int = 1000,
    puzzles_csv: Path | None = None,
    shards_per_group: int = 4,
    seed: int = 0,
    ema_decay: float = 0.0,
    compile_model: bool = True,
    checkpoint_path: Path | None = None,
    log_path: Path | None = None,
    run_meta: dict | None = None,
    init_best_val_loss: float = float("inf"),
    append_log: bool = False,
    train_loops: tuple[int, int] | None = None,
    resume_path: Path | None = None,
    teacher_policy: float = 0.0,
    teacher_value: float = 0.0,
    accum: int = 1,
) -> dict[str, float]:
    """Train `model`; returns the last validation metrics.

    `accum` splits each batch into that many equal micro-batches and accumulates their
    gradients before one optimizer step (same effective batch, less activation memory).

    `train_loops=(lo, hi)` samples the core loop count uniformly from `lo..hi` (inclusive)
    for each batch, from its own RNG so the data order matches a fixed-loop run.
    Evaluation and checkpoints always use the config's `n_loops`.

    `resume_path`: full training state (weights, EMA, optimizers, step, data position, RNGs)
    is written there at every evaluation and when the run is stopped with SIGINT/SIGTERM
    (it then returns `{"paused": 1.0, ...}` after the current step). If the file exists at
    start, training continues from it exactly where it stopped.
    """
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.manual_seed_all(seed)

    total_train = sum(len(s) for s in shards)
    steps_per_epoch = max(1, total_train // bs)
    total_steps = max_steps if max_steps is not None else epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * warmup_frac))
    if accum < 1 or bs % accum:
        raise ValueError(f"accum must be >= 1 and divide bs={bs}, got {accum}")

    loop_rng = np.random.default_rng(seed + 1)
    if train_loops is not None:
        lo, hi = train_loops
        if not 1 <= lo <= hi:
            raise ValueError(f"train_loops must satisfy 1 <= lo <= hi, got {train_loops}")

    train_mod: torch.nn.Module = model
    if compile_model and device.type == "cuda":
        if train_loops is None:
            train_mod = torch.compile(model)
        else:
            # One static graph per loop count (the loop is unrolled at trace time), plus
            # headroom for the validation batch shapes when there is no EMA copy.
            n_graphs = train_loops[1] - train_loops[0] + 1 + 4
            torch._dynamo.config.cache_size_limit = max(
                torch._dynamo.config.cache_size_limit, n_graphs
            )
            train_mod = torch.compile(model, dynamic=False)

    opts = build_optimizers(model, opt_name, lr, wd, device)
    use_bf16 = device.type == "cuda"
    rng = np.random.default_rng(seed)

    ema_model: ChessTransformer | None = None
    ema_params: list[torch.Tensor] = []
    src_params: list[torch.Tensor] = []
    if ema_decay > 0.0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_params = list(ema_model.parameters())
        src_params = list(model.parameters())

    best_val_loss = init_best_val_loss
    last_metrics: dict[str, float] = {}
    t0 = time.monotonic()
    log_file = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("a" if append_log else "w", encoding="utf-8")

    step = 0
    elapsed_offset = 0.0
    pass_rng_state = copy.deepcopy(rng.bit_generator.state)
    batch_in_pass = 0
    resume_skip = 0
    if resume_path is not None and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if state["total_steps"] != total_steps or state["bs"] != bs:
            raise ValueError(
                f"{resume_path} was saved for total_steps={state['total_steps']}, "
                f"bs={state['bs']}; this run has total_steps={total_steps}, bs={bs}"
            )
        model.load_state_dict(state["model"])
        if ema_model is not None:
            ema_model.load_state_dict(state["ema"])
        for opt, opt_state in zip(opts, state["opts"], strict=True):
            opt.load_state_dict(opt_state)
        step = state["step"]
        best_val_loss = state["best_val_loss"]
        elapsed_offset = state["elapsed_s"]
        pass_rng_state = state["pass_rng_state"]
        rng.bit_generator.state = copy.deepcopy(pass_rng_state)
        batch_in_pass = resume_skip = state["batch_in_pass"]
        loop_rng.bit_generator.state = state["loop_rng_state"]
        print(f"resumed from {resume_path} at step {step}/{total_steps}", flush=True)

    def _save_resume() -> None:
        if resume_path is None:
            return
        state = {
            "step": step,
            "total_steps": total_steps,
            "bs": bs,
            "model": model.state_dict(),
            "ema": ema_model.state_dict() if ema_model is not None else None,
            "opts": [opt.state_dict() for opt in opts],
            "best_val_loss": best_val_loss,
            "elapsed_s": elapsed_offset + time.monotonic() - t0,
            "pass_rng_state": pass_rng_state,
            "batch_in_pass": batch_in_pass,
            "loop_rng_state": loop_rng.bit_generator.state,
        }
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = resume_path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, resume_path)

    stop_requested = False

    def _request_stop(signum, _frame) -> None:
        # Only set the flag; a buffered print here can be re-entered by a second
        # signal (terminals often send SIGHUP then SIGTERM) and crash the run.
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            os.write(2, f"signal {signum}: pausing after this step\n".encode())

    old_handlers = {}
    if resume_path is not None:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            old_handlers[sig] = signal.signal(sig, _request_stop)

    running_loss = running_pol = running_val = running_rep = 0.0
    running_n = 0
    window_t0 = t0

    def _run_eval(cur_step: int) -> None:
        nonlocal best_val_loss, last_metrics, running_loss, running_pol, running_val, running_rep
        nonlocal running_n, window_t0
        eval_mod: torch.nn.Module = ema_model if ema_model is not None else train_mod
        save_mod: ChessTransformer = ema_model if ema_model is not None else model
        metrics = evaluate_valid(
            eval_mod,
            valid,
            device,
            multipv_tau=multipv_tau,
            value_weight=value_weight,
            reply_weight=reply_weight,
            teacher_policy=teacher_policy,
        )
        if puzzle_eval > 0 and puzzles_csv is not None and puzzles_csv.exists():
            metrics["puzzle_acc"] = quick_puzzle_score(
                save_mod, device, puzzles_csv, limit=puzzle_eval
            )

        now = time.monotonic()
        pos_s = (running_n * bs) / max(1e-6, now - window_t0) if running_n else 0.0
        tr_loss = running_loss / max(1, running_n)
        tr_pol = running_pol / max(1, running_n)
        tr_val = running_val / max(1, running_n)
        tr_rep = running_rep / max(1, running_n)
        cur_lr = opts[0].param_groups[0]["lr"]

        pz_str = (
            f"  pz{puzzle_eval} {metrics['puzzle_acc']:6.2%}" if "puzzle_acc" in metrics else ""
        )
        print(
            f"step {cur_step:6d}/{total_steps} ({cur_step * bs / 1e6:5.1f}M pos)  "
            f"lr {cur_lr:.2e}  loss {tr_loss:.3f} (p {tr_pol:.3f} v {tr_val:.3f} r {tr_rep:.3f}) | "
            f"val top1 {metrics['val_top1']:6.2%} top3 {metrics['val_top3']:6.2%} "
            f"mae {metrics['val_mae']:.4f}{pz_str}  "
            f"[{pos_s / 1e3:5.1f}k pos/s, {(elapsed_offset + now - t0) / 60:.1f}m]",
            flush=True,
        )
        if log_file is not None:
            entry = {
                "step": cur_step,
                "positions": cur_step * bs,
                "lr": cur_lr,
                "train_loss": tr_loss,
                "train_pol": tr_pol,
                "train_val": tr_val,
                "train_rep": tr_rep,
                "pos_per_s": pos_s,
                "elapsed_s": elapsed_offset + now - t0,
                **metrics,
            }
            log_file.write(json.dumps(entry) + "\n")
            log_file.flush()

        # Select best checkpoint by noiseless validation policy loss (avoids 1k-puzzle noise)
        val_loss_key = metrics["val_sel_loss"]
        if checkpoint_path is not None and val_loss_key < best_val_loss:
            best_val_loss = val_loss_key
            save_checkpoint(
                save_mod,
                checkpoint_path,
                **(run_meta or {}),
                step=cur_step,
                positions_seen=cur_step * bs,
                metrics=metrics,
            )
        last_metrics = metrics
        running_loss = running_pol = running_val = running_rep = 0.0
        running_n = 0
        _save_resume()
        window_t0 = time.monotonic()

    try:
        train_mod.train()
        paused = False
        while step < total_steps and not paused:
            batches = iter_shard_batches(
                shards, bs, rng, shards_per_group=shards_per_group, skip=resume_skip
            )
            resume_skip = 0
            for batch in batches:
                if step >= total_steps:
                    break
                if stop_requested:
                    _save_resume()
                    print(f"paused at step {step}; state saved to {resume_path}", flush=True)
                    paused = True
                    break
                cur_lr = lr_at_step(step, total_steps, lr, warmup_steps)
                for opt in opts:
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

                board, flags, moves, cps, reply = _to_tensors(batch, device)
                teacher = _teacher_tensors(batch, device)
                step_loops = (
                    int(loop_rng.integers(train_loops[0], train_loops[1] + 1))
                    if train_loops is not None
                    else None
                )
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                total = p_loss = v_loss = r_loss = 0.0
                for mb in range(accum):
                    sl = slice(mb * bs // accum, (mb + 1) * bs // accum)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        mb_total, mb_p, mb_v, mb_r = compute_losses(
                            train_mod,
                            board[sl],
                            flags[sl],
                            moves[sl],
                            cps[sl],
                            reply[sl],
                            multipv_tau=multipv_tau,
                            value_weight=value_weight,
                            reply_weight=reply_weight,
                            loops=step_loops,
                            teacher=None if teacher is None else tuple(t[sl] for t in teacher),
                            teacher_policy=teacher_policy,
                            teacher_value=teacher_value,
                        )
                    (mb_total / accum).backward()
                    total += mb_total.detach() / accum
                    p_loss += mb_p.detach() / accum
                    v_loss += mb_v.detach() / accum
                    r_loss += mb_r.detach() / accum
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                for opt in opts:
                    opt.step()

                if ema_model is not None:
                    eff_decay = min(ema_decay, (step + 10.0) / (step + 100.0))
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_params, src_params, 1.0 - eff_decay)

                running_loss += float(total)
                running_pol += float(p_loss)
                running_val += float(v_loss)
                running_rep += float(r_loss)
                running_n += 1
                step += 1
                batch_in_pass += 1

                if eval_every > 0 and step % eval_every == 0:
                    _run_eval(step)
            else:
                # Pass finished: the next pass starts from the current RNG state
                pass_rng_state = copy.deepcopy(rng.bit_generator.state)
                batch_in_pass = 0

        if paused:
            return {**last_metrics, "paused": 1.0}
        if running_n > 0 or not last_metrics:
            _run_eval(step)
        if checkpoint_path is not None:
            last_ckpt = checkpoint_path.with_stem(f"{checkpoint_path.stem}-last")
            save_checkpoint(
                ema_model if ema_model is not None else model,
                last_ckpt,
                **(run_meta or {}),
                step=step,
                positions_seen=step * bs,
                metrics=last_metrics,
            )
        if resume_path is not None and resume_path.exists():
            resume_path.unlink()  # finished: the final checkpoints supersede it
    finally:
        if log_file is not None:
            log_file.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)

    model.eval()
    return last_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="train_transformer",
        description="Train a searchless 64-square Policy+Value Transformer on Eval DB shards.",
    )
    parser.add_argument("name", help="model name; saved to data/models/<name>.pt")
    parser.add_argument(
        "--data",
        type=Path,
        default=DATASETS_DIR / "eval-d20",
        help="directory of eval_db shards",
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="1m")
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--loops", type=int, default=None, help="core loop count")
    parser.add_argument("--prelude", type=int, default=None, help="unique prelude blocks")
    parser.add_argument("--coda", type=int, default=None, help="unique coda blocks")
    parser.add_argument("--recall", choices=("none", "add", "concat"), default=None)
    parser.add_argument("--no-loop-emb", action="store_true", help="drop per-loop embeddings")
    parser.add_argument(
        "--relax",
        action="store_true",
        help="per-visit RMSNorm and relative-position bias deltas for repeated blocks",
    )
    parser.add_argument(
        "--relax-rank", type=int, default=0, help="per-visit rank-r LoRA on Q and K (0 = off)"
    )
    parser.add_argument(
        "--relax-ffn-rank",
        type=int,
        default=0,
        help="per-visit rank-r LoRA on FFN w12 and w3 (0 = off)",
    )
    parser.add_argument(
        "--accum",
        type=int,
        default=1,
        help="split each batch into N micro-batches with gradient accumulation (less memory)",
    )
    parser.add_argument(
        "--grad-ckpt",
        action="store_true",
        help="activation checkpointing: recompute block activations in backward (less memory)",
    )
    parser.add_argument(
        "--schedule",
        type=parse_schedule,
        default=None,
        help="block execution order, e.g. '0-3*2,4-7*2' (staged) or '0-7*2' (cycle); "
        "'a-b' is a range, '*k' repeats the item; replaces --loops",
    )
    parser.add_argument(
        "--train-loops",
        default=None,
        metavar="LO:HI",
        help="sample the core loop count uniformly from LO..HI each training step",
    )
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--d-pol", type=int, default=None)
    parser.add_argument("--smolgen", type=int, default=None, help="smolgen_dim (0 to disable)")
    parser.add_argument("--no-reply-head", action="store_true")

    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=None, help="override total gradient steps")
    parser.add_argument("--bs", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--opt", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="initialize model weights (and best val loss) from an existing checkpoint",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="teacher label directory (train/bt4_labels.py); trains on its labelled shards",
    )
    parser.add_argument(
        "--teacher-policy", type=float, default=1.0, help="teacher share of the policy loss"
    )
    parser.add_argument(
        "--teacher-value", type=float, default=0.5, help="teacher share of the value target"
    )
    parser.add_argument("--multipv-tau", type=float, default=0.02)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--reply-weight", type=float, default=0.25)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument(
        "--puzzle-eval",
        type=int,
        default=1000,
        help="puzzles to score at each eval checkpoint (0 to disable)",
    )
    parser.add_argument("--puzzles", type=Path, default=DEFAULT_PUZZLES)
    parser.add_argument("--shards-per-group", type=int, default=4)
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="weight EMA decay (e.g. 0.9995; 0 to disable)",
    )
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--skip-shards",
        default=None,
        metavar="I,J,...",
        help="train only on the other shards (indices into the sorted shard-*.bin list)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from data/models/<name>-resume.pt (rerun the same command plus --resume);"
        " that file is written at each eval and on Ctrl-C/SIGTERM, which pause the run",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    base = PRESETS[args.preset]
    cfg = TransformerConfig(
        d_model=args.d_model if args.d_model is not None else base.d_model,
        n_layers=args.layers if args.layers is not None else base.n_layers,
        n_loops=args.loops if args.loops is not None else base.n_loops,
        n_prelude=args.prelude if args.prelude is not None else base.n_prelude,
        n_coda=args.coda if args.coda is not None else base.n_coda,
        recall=args.recall if args.recall is not None else base.recall,
        loop_emb=base.loop_emb and not args.no_loop_emb,
        schedule=args.schedule if args.schedule is not None else base.schedule,
        relax_norm_bias=args.relax or base.relax_norm_bias,
        relax_rank=args.relax_rank or base.relax_rank,
        relax_ffn_rank=args.relax_ffn_rank or base.relax_ffn_rank,
        n_heads=args.heads if args.heads is not None else base.n_heads,
        d_ff=args.d_ff if args.d_ff is not None else base.d_ff,
        d_pol=args.d_pol if args.d_pol is not None else base.d_pol,
        smolgen_dim=args.smolgen if args.smolgen is not None else base.smolgen_dim,
        smolgen_compress=base.smolgen_compress,
        smolgen_gen=base.smolgen_gen,
        use_reply_head=not args.no_reply_head,
    )

    train_loops: tuple[int, int] | None = None
    if args.train_loops is not None:
        lo_s, _, hi_s = args.train_loops.partition(":")
        train_loops = (int(lo_s), int(hi_s or lo_s))

    resume_path = MODELS_DIR / f"{args.name}-resume.pt"
    if args.resume and not resume_path.exists():
        raise FileNotFoundError(f"--resume given but {resume_path} does not exist")
    if not args.resume and resume_path.exists():
        raise FileExistsError(
            f"{resume_path} exists from a paused run: pass --resume to continue it, "
            "or delete it to start over"
        )

    if args.labels is not None:
        shards, shard_ids, valid = open_labelled(args.data, args.labels)
        teacher_policy, teacher_value = args.teacher_policy, args.teacher_value
        if not 0.0 <= teacher_policy <= 1.0 or not 0.0 <= teacher_value <= 1.0:
            raise ValueError("--teacher-policy and --teacher-value must be in [0, 1]")
    else:
        shards, valid = open_shards(args.data)
        shard_ids = list(range(len(shards)))
        teacher_policy = teacher_value = 0.0
    if not shards:
        raise FileNotFoundError(f"no (labelled) shard-*.bin files found in {args.data}")
    skip_shards: list[int] = []
    if args.skip_shards:
        skip_shards = sorted({int(x) for x in args.skip_shards.split(",") if x.strip()})
        if skip_shards and not 0 <= skip_shards[0] <= skip_shards[-1] <= max(shard_ids):
            raise ValueError(f"--skip-shards indices must be in 0..{max(shard_ids)}")
        skip_set = set(skip_shards)
        shards = [s for i, s in zip(shard_ids, shards, strict=True) if i not in skip_set]
    n_train = sum(len(s) for s in shards)

    torch.manual_seed(args.seed)
    init_best_val_loss = float("inf")
    if args.init_from is not None:
        model, init_meta = load_checkpoint(args.init_from, args.device)
        cfg = model.cfg
        prior = init_meta.get("metrics", {})
        if init_meta.get("teacher_policy", 0.0) == teacher_policy:
            init_best_val_loss = float(prior.get("val_sel_loss", prior.get("val_pol_loss", "inf")))
        print(
            f"initialized weights from {args.init_from} "
            f"(prior step={init_meta.get('step')}, best selection loss={init_best_val_loss:.4f})",
            flush=True,
        )
    else:
        model = ChessTransformer(cfg).to(args.device)
    model.grad_ckpt = args.grad_ckpt
    total_params = count_params(model, inference_only=False)
    inf_params = count_params(model, inference_only=True)
    print(
        f"model {args.name}: {inf_params:,} inference params ({total_params:,} total) | "
        f"arch={asdict(cfg)}",
        flush=True,
    )
    print(
        f"data {args.data}: {n_train:,} train ({len(shards)} shards"
        f"{f', {len(skip_shards)} skipped' if skip_shards else ''}), {len(valid):,} valid | "
        f"opt={args.opt}, bs={args.bs}, lr={args.lr}, device={args.device}",
        flush=True,
    )

    out_ckpt = MODELS_DIR / f"{args.name}.pt"
    log_path = REPO_ROOT / "runs" / "train" / args.name / "history.jsonl"
    run_meta = {
        "name": args.name,
        "trained": dt.date.today().isoformat(),
        "data": str(args.data),
        "params": inf_params,
        "total_params": total_params,
        "preset": args.preset,
        "opt": args.opt,
        "train_loops": list(train_loops) if train_loops is not None else None,
        "skip_shards": skip_shards,
        "seed": args.seed,
        "init_from": str(args.init_from) if args.init_from is not None else None,
        "labels": str(args.labels) if args.labels is not None else None,
        "teacher_policy": teacher_policy,
        "teacher_value": teacher_value,
    }
    metrics = train_model(
        model,
        shards,
        valid,
        epochs=args.epochs,
        max_steps=args.steps,
        bs=args.bs,
        lr=args.lr,
        wd=args.wd,
        opt_name=args.opt,
        warmup_frac=args.warmup_frac,
        multipv_tau=args.multipv_tau,
        value_weight=args.value_weight,
        reply_weight=0.0 if args.no_reply_head else args.reply_weight,
        eval_every=args.eval_every,
        puzzle_eval=args.puzzle_eval,
        puzzles_csv=args.puzzles,
        shards_per_group=args.shards_per_group,
        seed=args.seed,
        ema_decay=args.ema_decay,
        compile_model=not args.no_compile,
        checkpoint_path=out_ckpt,
        log_path=log_path,
        run_meta=run_meta,
        init_best_val_loss=init_best_val_loss,
        append_log=args.init_from is not None or args.resume,
        train_loops=train_loops,
        resume_path=resume_path,
        teacher_policy=teacher_policy,
        teacher_value=teacher_value,
        accum=args.accum,
    )
    if metrics.get("paused"):
        print(f"paused; continue with the same command plus --resume ({resume_path})", flush=True)
        return 0
    if out_ckpt.exists():
        print(f"best checkpoint saved -> {out_ckpt}  (final metrics: {metrics})", flush=True)
    else:
        print(
            f"no checkpoint beat the init's selection loss ({init_best_val_loss:.4f}); "
            f"final weights -> {out_ckpt.with_stem(out_ckpt.stem + '-last')}  "
            f"(final metrics: {metrics})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

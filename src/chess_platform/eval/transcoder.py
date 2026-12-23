"""M1: Cross-Loop Transcoders (CLTs) for shared FFN weights in looped `ChessTransformer`s.

Adapts sparse FFN transcoders (Chessformer §6.2; Top-K + AuxK dead-feature revival) across
all visits `v = 0 .. V-1` of a single shared physical block `model.blocks[block_idx]`.

By fitting ONE shared sparse dictionary `(x_pre_ffn -> ffn_out)` jointly over all visits,
the transcoder directly measures how weight-tied looping computes:
- **Visit-multiplexed specialists** (low normalized visit entropy `H_v / log V`, max visit
  share >= 0.75): distinct sub-algorithms stored in orthogonal subspaces of the same weights.
- **Loop-invariant primitives** (high normalized visit entropy >= 0.80): shared chess
  computations reused across iterative steps.

Usage (once GPU is idle):
    uv run python -m chess_platform.eval.transcoder \\
        --ckpt data/models/lp3.5m-6x256x4.pt --block 5 --boards 2048 \\
        --expansion 8 --k 32 --steps 2000 --out runs/interp/clt-lp3.5m-b5
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DATASETS_DIR
from ..engines.base import pick_device
from ..nn.transformer import ChessTransformer, load_checkpoint
from ..train.eval_db import RECORD_DTYPE


@dataclass
class TranscoderConfig:
    d_model: int
    n_features: int
    k: int = 32
    aux_k: int = 64
    aux_coef: float = 1.0 / 32.0
    dead_steps: int = 200
    n_visits: int = 1
    block_idx: int = 0
    use_normed_input: bool = True


class CrossLoopTranscoder(nn.Module):
    """Top-K sparse FFN transcoder shared across all visits of a looped transformer block.

    Maps pre-FFN activations `x [..., d_model]` to FFN residual updates `y [..., d_model]`:
        z = TopK(ReLU((x - b_pre) @ W_enc + b_enc), k)
        y_hat = z @ W_dec + b_dec
    with unit-L2-norm decoder rows (`W_dec [n_features, d_model]`) and AuxK dead-latent loss.
    """

    def __init__(self, cfg: TranscoderConfig) -> None:
        super().__init__()
        if cfg.k < 1 or cfg.k > cfg.n_features:
            raise ValueError(f"k={cfg.k} must be in [1, {cfg.n_features}]")
        self.cfg = cfg
        self.b_pre = nn.Parameter(torch.zeros(cfg.d_model))
        self.w_enc = nn.Parameter(torch.empty(cfg.d_model, cfg.n_features))
        self.b_enc = nn.Parameter(torch.zeros(cfg.n_features))
        self.w_dec = nn.Parameter(torch.empty(cfg.n_features, cfg.d_model))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_model))
        self.register_buffer("steps_since_active", torch.zeros(cfg.n_features, dtype=torch.long))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.w_dec, a=math.sqrt(5))
        self.normalize_decoder_()
        # Tied initialization (standard SAE/transcoder stability practice)
        with torch.no_grad():
            self.w_enc.copy_(self.w_dec.t())

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        norms = self.w_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.w_dec.div_(norms)

    @torch.no_grad()
    def project_decoder_grad_(self) -> None:
        """Remove radial gradient component parallel to unit-norm decoder rows."""
        if self.w_dec.grad is None:
            return
        dot = (self.w_dec.grad * self.w_dec).sum(dim=-1, keepdim=True)
        self.w_dec.grad.sub_(dot * self.w_dec)

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu((x - self.b_pre) @ self.w_enc + self.b_enc)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sparse activations `z [..., n_features]` and top-k indices `[..., k]`."""
        pre = self.encode_pre(x)
        vals, idx = torch.topk(pre, k=self.cfg.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z, idx

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.w_dec + self.b_dec

    def forward(
        self,
        x: torch.Tensor,
        y_target: torch.Tensor | None = None,
        *,
        update_dead: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(y_hat, z, aux_loss)` (with `aux_loss = 0` when `y_target is None`)."""
        pre = self.encode_pre(x)
        vals, idx = torch.topk(pre, k=self.cfg.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        y_hat = self.decode(z)

        if update_dead:
            with torch.no_grad():
                flat_z = z.reshape(-1, self.cfg.n_features)
                active = (flat_z > 0).any(dim=0)
                self.steps_since_active.add_(1)
                self.steps_since_active[active] = 0

        aux_loss = y_hat.new_zeros(())
        if y_target is not None and self.cfg.aux_coef > 0.0 and self.cfg.aux_k > 0:
            dead_mask = self.steps_since_active >= self.cfg.dead_steps
            n_dead = int(dead_mask.sum().item())
            if n_dead > 0:
                residual = (y_target - y_hat).detach()
                k_aux = min(self.cfg.aux_k, n_dead)
                pre_dead = pre.masked_fill(~dead_mask, -1.0)
                aux_vals, aux_idx = torch.topk(pre_dead, k=k_aux, dim=-1)
                aux_vals = aux_vals.clamp_min(0.0)
                z_aux = torch.zeros_like(pre)
                z_aux.scatter_(-1, aux_idx, aux_vals)
                e_hat = z_aux @ self.w_dec
                aux_loss = F.mse_loss(e_hat, residual)

        return y_hat, z, aux_loss


@torch.inference_mode()
def capture_ffn_io(
    model: ChessTransformer,
    boards: torch.Tensor,
    flags: torch.Tensor,
    block_idx: int,
    device: torch.device,
    *,
    batch_size: int = 256,
    use_normed_input: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture exact `(ffn_in, ffn_out)` across all visits of `model.blocks[block_idx]`.

    Handles both `n_loops` and `schedule` models, including per-visit `relax_norm2` and
    `relax_ffn_lora` corrections, without modifying `ChessTransformer`.

    Returns CPU float32 tensors `(x_in, y_out)` of shape `[V, N, 64, d_model]`.
    """
    if not (0 <= block_idx < len(model.blocks)):
        raise ValueError(f"block_idx={block_idx} out of range [0, {len(model.blocks)})")
    model.eval()
    blk = model.blocks[block_idx]
    use_bf16 = device.type == "cuda"

    all_x: list[list[torch.Tensor]] = []
    all_y: list[list[torch.Tensor]] = []
    visit_x: list[torch.Tensor] = []
    visit_y: list[torch.Tensor] = []
    state: dict[str, torch.Tensor | int | None] = {"x_in": None, "proj_out": None, "visit": 0}

    def _pre_blk(_mod, args, kwargs):
        state["x_in"] = args[0]
        state["visit"] = int(kwargs.get("visit", args[3] if len(args) > 3 else 0))

    def _post_proj(_mod, _args, out):
        state["proj_out"] = out

    def _post_blk(_mod, _args, out):
        x_in = state["x_in"]
        proj_out = state["proj_out"]
        visit = int(state["visit"] or 0)
        assert isinstance(x_in, torch.Tensor) and isinstance(proj_out, torch.Tensor)
        x_mid = x_in + proj_out
        ffn_out = out - x_mid
        if use_normed_input:
            j = min(visit, blk.n_extra) - 1
            if j >= 0 and blk.relax_norm_bias:
                h2 = F.rms_norm(
                    x_mid,
                    (blk.d_model,),
                    blk.norm2.weight + blk.relax_norm2[j],
                    blk.norm2.eps,
                )
            else:
                h2 = blk.norm2(x_mid)
            visit_x.append(h2.float().cpu())
        else:
            visit_x.append(x_mid.float().cpu())
        visit_y.append(ffn_out.float().cpu())

    n = boards.shape[0]
    h1 = blk.register_forward_pre_hook(_pre_blk, with_kwargs=True)
    h2 = blk.proj.register_forward_hook(_post_proj)
    h3 = blk.register_forward_hook(_post_blk)
    try:
        for i0 in range(0, n, batch_size):
            i1 = min(i0 + batch_size, n)
            b_t = boards[i0:i1].to(device, non_blocking=use_bf16)
            f_t = flags[i0:i1].to(device, non_blocking=use_bf16)
            visit_x.clear()
            visit_y.clear()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                model(b_t, f_t)

            if not all_x:
                all_x = [[] for _ in range(len(visit_x))]
                all_y = [[] for _ in range(len(visit_y))]
            for v_i, (vx, vy) in enumerate(zip(visit_x, visit_y, strict=True)):
                all_x[v_i].append(vx)
                all_y[v_i].append(vy)
    finally:
        h1.remove()
        h2.remove()
        h3.remove()

    x_cat = torch.stack([torch.cat(chunks, dim=0) for chunks in all_x], dim=0)
    y_cat = torch.stack([torch.cat(chunks, dim=0) for chunks in all_y], dim=0)
    return x_cat, y_cat


def train_transcoder(
    x_in: torch.Tensor,
    y_out: torch.Tensor,
    cfg: TranscoderConfig,
    *,
    device: torch.device,
    steps: int = 1000,
    batch_size: int = 4096,
    lr: float = 1e-3,
    seed: int = 0,
) -> tuple[CrossLoopTranscoder, list[dict[str, float]]]:
    """Train a `CrossLoopTranscoder` jointly across all visits in `(x_in, y_out)`.

    `x_in` and `y_out` have shape `[V, N, 64, d_model]` (or `[M, d_model]`).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    flat_x = x_in.reshape(-1, cfg.d_model).contiguous()
    flat_y = y_out.reshape(-1, cfg.d_model).contiguous()
    n_tok = flat_x.shape[0]

    clt = CrossLoopTranscoder(cfg).to(device)
    with torch.no_grad():
        # Geometric median / mean centering stabilizes early training
        sample_idx = torch.from_numpy(rng.integers(0, n_tok, size=min(n_tok, 16384)))
        clt.b_pre.copy_(flat_x[sample_idx].mean(dim=0).to(device))
        clt.b_dec.copy_(flat_y[sample_idx].mean(dim=0).to(device))

    opt = torch.optim.Adam(clt.parameters(), lr=lr, betas=(0.9, 0.999))
    history: list[dict[str, float]] = []
    use_bf16 = device.type == "cuda"
    bs = min(batch_size, n_tok)

    clt.train()
    for step in range(1, steps + 1):
        # Cosine LR decay tail over final 20% of steps
        if step > int(0.8 * steps):
            t = (step - 0.8 * steps) / max(0.2 * steps, 1.0)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * t)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

        idx = torch.from_numpy(rng.integers(0, n_tok, size=bs))
        xb = flat_x[idx].to(device, non_blocking=use_bf16)
        yb = flat_y[idx].to(device, non_blocking=use_bf16)

        opt.zero_grad(set_to_none=True)
        y_hat, _, aux_loss = clt(xb, yb, update_dead=True)
        mse = F.mse_loss(y_hat, yb)
        loss = mse + cfg.aux_coef * aux_loss
        loss.backward()
        clt.project_decoder_grad_()
        torch.nn.utils.clip_grad_norm_(clt.parameters(), 1.0)
        opt.step()
        clt.normalize_decoder_()

        if step == 1 or step == steps or step % max(1, steps // 10) == 0:
            with torch.no_grad():
                var = yb.var(dim=0, unbiased=False).sum().clamp_min(1e-8)
                fvu = float(((yb - y_hat).pow(2).sum(dim=-1).mean() / var).item())
                dead = float((clt.steps_since_active >= cfg.dead_steps).float().mean().item())
            history.append(
                {
                    "step": float(step),
                    "mse": float(mse.item()),
                    "aux": float(aux_loss.item()),
                    "fvu": fvu,
                    "r2": 1.0 - fvu,
                    "dead_frac": dead,
                }
            )
    clt.eval()
    return clt, history


@torch.inference_mode()
def analyze_visit_multiplexing(
    clt: CrossLoopTranscoder,
    x_in: torch.Tensor,
    y_out: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 4096,
    specialist_thresh: float = 0.75,
    shared_entropy_thresh: float = 0.80,
) -> dict[str, object]:
    """Measure per-visit FVU/R², feature visit-specificity entropy, and cross-visit overlap.

    `x_in`, `y_out` must have shape `[V, N, 64, d_model]`.
    """
    if x_in.ndim != 4 or y_out.shape != x_in.shape:
        raise ValueError(
            f"expected [V, N, 64, D], got {tuple(x_in.shape)} and {tuple(y_out.shape)}"
        )
    v_cnt, n_boards, n_sq, d_model = x_in.shape
    n_tok_per_visit = n_boards * n_sq
    n_feat = clt.cfg.n_features

    clt.eval()
    fire_counts = torch.zeros((v_cnt, n_feat), dtype=torch.float64)
    per_visit_fvu: list[float] = []
    per_visit_r2: list[float] = []
    per_visit_l0: list[float] = []

    # Store top-k indices on CPU for pairwise same-token cross-visit overlap
    visit_topk: list[torch.Tensor] = []

    for v in range(v_cnt):
        xv = x_in[v].reshape(n_tok_per_visit, d_model)
        yv = y_out[v].reshape(n_tok_per_visit, d_model)
        sq_err = 0.0
        l0_sum = 0.0
        idx_chunks: list[torch.Tensor] = []
        for i0 in range(0, n_tok_per_visit, batch_size):
            i1 = min(i0 + batch_size, n_tok_per_visit)
            xb = xv[i0:i1].to(device)
            yb = yv[i0:i1].to(device)
            y_hat, z, _ = clt(xb)
            sq_err += float((yb - y_hat).pow(2).sum().item())
            active = z > 0
            l0_sum += float(active.sum().item())
            fire_counts[v] += active.sum(dim=0).double().cpu()
            _, tk = torch.topk(z, k=clt.cfg.k, dim=-1)
            idx_chunks.append(tk.cpu())

        visit_topk.append(torch.cat(idx_chunks, dim=0))
        y_var = float((yv - yv.mean(dim=0, keepdim=True)).pow(2).sum().item())
        fvu = sq_err / max(y_var, 1e-8)
        per_visit_fvu.append(fvu)
        per_visit_r2.append(1.0 - fvu)
        per_visit_l0.append(l0_sum / n_tok_per_visit)

    total_fires = fire_counts.sum(dim=0)  # [n_feat]
    alive = total_fires > 0
    n_alive = int(alive.sum().item())

    if n_alive > 0 and v_cnt > 1:
        p_v = fire_counts[:, alive] / total_fires[alive].unsqueeze(0)  # [V, n_alive]
        ent = -(p_v * p_v.clamp_min(1e-12).log()).sum(dim=0) / math.log(v_cnt)
        max_share, dom_visit = p_v.max(dim=0)
        mean_norm_ent = float(ent.mean().item())
        median_norm_ent = float(ent.median().item())
        specialist_frac = float((max_share >= specialist_thresh).float().mean().item())
        shared_frac = float((ent >= shared_entropy_thresh).float().mean().item())
        dom_counts = [
            int(((max_share >= specialist_thresh) & (dom_visit == v)).sum().item())
            for v in range(v_cnt)
        ]
    else:
        mean_norm_ent = 0.0
        median_norm_ent = 0.0
        specialist_frac = 0.0
        shared_frac = 1.0 if n_alive > 0 else 0.0
        dom_counts = [0] * v_cnt

    # Same-token cross-visit Jaccard overlap matrix [V, V] on up to 4096 tokens
    sample_n = min(n_tok_per_visit, 4096)
    jaccard = [[1.0 if i == j else 0.0 for j in range(v_cnt)] for i in range(v_cnt)]
    k_act = clt.cfg.k
    for i in range(v_cnt):
        ai = visit_topk[i][:sample_n]  # [S, k]
        for j in range(i + 1, v_cnt):
            aj = visit_topk[j][:sample_n]  # [S, k]
            # Exact intersection per token via broadcasting [S, k, k]
            inter = (ai.unsqueeze(2) == aj.unsqueeze(1)).any(dim=2).sum(dim=1).float()
            union = (2 * k_act - inter).clamp_min(1.0)
            ov = float((inter / union).mean().item())
            jaccard[i][j] = ov
            jaccard[j][i] = ov

    return {
        "n_visits": v_cnt,
        "n_features": n_feat,
        "n_alive": n_alive,
        "dead_frac": 1.0 - n_alive / max(n_feat, 1),
        "per_visit_fvu": per_visit_fvu,
        "per_visit_r2": per_visit_r2,
        "per_visit_l0": per_visit_l0,
        "mean_visit_entropy": mean_norm_ent,
        "median_visit_entropy": median_norm_ent,
        "specialist_frac": specialist_frac,
        "shared_frac": shared_frac,
        "specialist_counts_by_visit": dom_counts,
        "token_jaccard_matrix": jaccard,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train and analyze M1 Cross-Loop Transcoder.")
    ap.add_argument("--ckpt", type=Path, required=True, help="Looped ChessTransformer .pt path")
    ap.add_argument("--block", type=int, default=-1, help="Block index (-1 = last block)")
    ap.add_argument(
        "--data",
        type=Path,
        default=DATASETS_DIR / "eval-d20-full" / "valid.bin",
        help="Eval-DB .bin file for board sampling",
    )
    ap.add_argument("--boards", type=int, default=2048, help="Number of boards to cache")
    ap.add_argument("--expansion", type=int, default=8, help="Dictionary width = expansion*d_model")
    ap.add_argument("--k", type=int, default=32, help="Top-K active features per square")
    ap.add_argument("--steps", type=int, default=2000, help="Transcoder optimization steps")
    ap.add_argument("--bs", type=int, default=4096, help="Token minibatch size")
    ap.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    model, _ = load_checkpoint(args.ckpt, device)
    block_idx = len(model.blocks) + args.block if args.block < 0 else args.block

    recs = np.memmap(args.data, dtype=RECORD_DTYPE, mode="r")[: args.boards]
    boards = torch.from_numpy(np.array(recs["board"], copy=True))
    flags = torch.from_numpy(np.array(recs["flags"], copy=True))

    x_in, y_out = capture_ffn_io(model, boards, flags, block_idx, device)
    v_cnt = int(x_in.shape[0])
    n_split = max(1, int(0.9 * args.boards))
    cfg = TranscoderConfig(
        d_model=model.cfg.d_model,
        n_features=args.expansion * model.cfg.d_model,
        k=args.k,
        n_visits=v_cnt,
        block_idx=block_idx,
    )
    clt, history = train_transcoder(
        x_in[:, :n_split],
        y_out[:, :n_split],
        cfg,
        device=device,
        steps=args.steps,
        batch_size=args.bs,
        lr=args.lr,
        seed=args.seed,
    )
    val_metrics = analyze_visit_multiplexing(
        clt, x_in[:, n_split:], y_out[:, n_split:], device=device
    )

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(cfg), "state_dict": clt.state_dict()}, args.out / "clt.pt")
    report = {
        "ckpt": str(args.ckpt),
        "cfg": asdict(cfg),
        "train_history": history,
        "val_multiplexing": val_metrics,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"CLT b{block_idx} ({v_cnt} visits, {cfg.n_features} feats, k={cfg.k}): "
        f"val R²={[round(r, 3) for r in val_metrics['per_visit_r2']]} | "
        f"dead={val_metrics['dead_frac']:.1%} | "
        f"visit_ent={val_metrics['mean_visit_entropy']:.3f} | "
        f"spec={val_metrics['specialist_frac']:.1%} shared={val_metrics['shared_frac']:.1%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

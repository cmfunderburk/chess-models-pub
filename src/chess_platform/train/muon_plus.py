"""Upgraded Muon & Cautious AdamW optimizers for Transformer pre-training.

Implements three Tier-1 optimizer upgrades from recent pre-training literature while
preserving 100% checkpoint/module compatibility with fused `qkv` and SwiGLU `w12` layers:

1. **Split QKV / SwiGLU orthogonalization:** Slices fused `[3d, d]` `qkv` and `[2*d_ff, d]`
   `w12` momentum matrices along `dim=0` before orthogonalization so Newton-Schulz does not
   couple the singular spectra of Q/K/V or gate/up, and applies Moonshot RMS matching
   (`0.2 * sqrt(max(A_slice, B))`) using each logical projection's true shape.
2. **Polar Express (Amsel et al., arXiv:2505.16932):** Replaces fixed quintic Newton-Schulz
   coefficients with iteration-specific 5-step BF16 minimax polynomials (with `1.01` norm
   safety factor) for >2x tighter polar convergence at identical FLOPs.
3. **Cautious Weight Decay (Chen et al., ICLR 2026):** Applies decoupled weight decay only
   to coordinates whose sign aligns with the preconditioned update (`update * param >= 0`).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer, ParamsT

VANILLA_NS_COEFFS: tuple[tuple[float, float, float], ...] = ((3.4445, -4.7750, 2.0315),) * 5

# Exact 5-step BF16 Polar Express Remez coefficients (Amsel et al. 2025, safety=1.01)
POLAR_EXPRESS_5_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451052316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.368129193342300, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def orthogonalize_2d(
    grad: Tensor,
    *,
    polar_express: bool = True,
    eps: float = 1e-7,
) -> Tensor:
    """Approximate the polar factor `U V^T` of a 2D tensor in BF16 (5 quintic steps)."""
    if grad.ndim != 2:
        raise ValueError(f"orthogonalize_2d expects a 2D tensor, got shape {tuple(grad.shape)}")
    coeffs = POLAR_EXPRESS_5_COEFFS if polar_express else VANILLA_NS_COEFFS
    safety = 1.01 if polar_express else 1.0

    x = grad.to(dtype=torch.bfloat16, copy=True)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    denom = x.norm().clamp(min=eps) * safety
    x.div_(denom)
    for a, b, c in coeffs:
        gram = x @ x.T
        gram_upd = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, gram_upd, x, beta=a)
    if transposed:
        x = x.T
    return x


def adjust_muon_lr(lr: float, adjust_lr_fn: str | None, shape: tuple[int, int]) -> float:
    """Shape-aware Muon LR multiplier matching `torch.optim.Muon`."""
    a, b = shape
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return lr * math.sqrt(max(1.0, a / b))
    if adjust_lr_fn == "match_rms_adamw":
        return lr * (0.2 * math.sqrt(max(a, b)))
    if adjust_lr_fn == "spectral_unclamped":
        return lr * math.sqrt(a / b)
    raise ValueError(f"unknown adjust_lr_fn {adjust_lr_fn!r}")


class MuonPlus(Optimizer):
    """Muon with optional Split-QKV/SwiGLU slicing, Polar Express, and Cautious Weight Decay.

    With `split_chunks=1`, `polar_express=False`, `cautious_wd=False`, matches
    `torch.optim.Muon` mathematically and shares the same `momentum_buffer` state format.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        weight_decay: float = 0.05,
        momentum: float = 0.95,
        nesterov: bool = True,
        eps: float = 1e-7,
        adjust_lr_fn: str | None = "match_rms_adamw",
        split_chunks: int = 1,
        polar_express: bool = True,
        cautious_wd: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"lr must be >= 0, got {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if split_chunks < 1:
            raise ValueError(f"split_chunks must be >= 1, got {split_chunks}")

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "eps": eps,
            "adjust_lr_fn": adjust_lr_fn,
            "split_chunks": split_chunks,
            "polar_express": polar_express,
            "cautious_wd": cautious_wd,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            chunks = int(group["split_chunks"])
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"MuonPlus only supports 2D params, got {tuple(p.shape)}")
                if p.size(0) % chunks != 0:
                    raise ValueError(
                        f"param dim0={p.size(0)} not divisible by split_chunks={chunks}"
                    )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            eps = float(group["eps"])
            adjust_lr_fn = group["adjust_lr_fn"]
            chunks = int(group["split_chunks"])
            polar_express = bool(group["polar_express"])
            cautious_wd = bool(group["cautious_wd"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(grad, memory_format=torch.preserve_format)
                    state["momentum_buffer"] = buf

                # Exact PyTorch torch.optim.Muon momentum/Nesterov convention
                buf.lerp_(grad, 1.0 - momentum)
                upd_in = grad.lerp(buf, momentum) if nesterov else buf

                if chunks == 1:
                    self._apply_slice(
                        p,
                        upd_in,
                        lr=lr,
                        wd=wd,
                        eps=eps,
                        adjust_lr_fn=adjust_lr_fn,
                        polar_express=polar_express,
                        cautious_wd=cautious_wd,
                    )
                else:
                    step_rows = p.size(0) // chunks
                    for c_idx in range(chunks):
                        s = c_idx * step_rows
                        e = s + step_rows
                        self._apply_slice(
                            p[s:e],
                            upd_in[s:e],
                            lr=lr,
                            wd=wd,
                            eps=eps,
                            adjust_lr_fn=adjust_lr_fn,
                            polar_express=polar_express,
                            cautious_wd=cautious_wd,
                        )
        return loss

    @staticmethod
    def _apply_slice(
        p_slice: Tensor,
        upd_in: Tensor,
        *,
        lr: float,
        wd: float,
        eps: float,
        adjust_lr_fn: str | None,
        polar_express: bool,
        cautious_wd: bool,
    ) -> None:
        ortho = orthogonalize_2d(upd_in, polar_express=polar_express, eps=eps)
        adj_lr = adjust_muon_lr(lr, adjust_lr_fn, (p_slice.size(0), p_slice.size(1)))
        if wd != 0.0:
            if cautious_wd:
                mask = (ortho.to(p_slice.dtype) * p_slice >= 0).to(p_slice.dtype)
                p_slice.addcmul_(p_slice, mask, value=-lr * wd)
            else:
                p_slice.mul_(1.0 - lr * wd)
        p_slice.add_(ortho, alpha=-adj_lr)


class CautiousAdamW(Optimizer):
    """Decoupled AdamW with Cautious Weight Decay (`mask = (update * param >= 0)`)."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"lr must be >= 0, got {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                state["step"] += 1
                t = state["step"]
                m = state["exp_avg"]
                v = state["exp_avg_sq"]

                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - beta1**t
                bc2 = 1.0 - beta2**t
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                update = (m / bc1) / denom

                if wd != 0.0:
                    mask = (update * p >= 0).to(p.dtype)
                    p.addcmul_(p, mask, value=-lr * wd)
                p.add_(update, alpha=-lr)
        return loss

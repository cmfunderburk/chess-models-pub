"""Lc0 attention-body networks (BT4 and relatives) in plain PyTorch, for fast batched use as
a teacher.

The layout follows lc0's ONNX exporter (`src/neural/onnx/converter.cc`, GPL-3.0):

    planes [B, 112, 8, 8] -> 64 square tokens x 112
    dense embedding: the 12 current-piece planes of all 64 squares -> Linear -> 64 x E_d,
        concatenated to every token -> Linear -> mish -> LayerNorm -> x mult_gate + add_gate
        -> FFN (residual scaled by alpha) -> LayerNorm
    N post-LayerNorm encoder layers: MHA with smolgen logits added, residual * alpha,
        LayerNorm, FFN (mish) with residual * alpha, LayerNorm
    policy: Linear + mish, Q/K, logits Q K^T / sqrt(d) over 64x64 from-to pairs, plus
        promotion logits from K of the last rank, gathered into lc0's 1858 moves
    value: Linear + mish per square -> flatten -> 128 -> mish -> 3 (W, D, L) softmax

`alpha = (2 N)^-0.25` (DeepNet). LayerNorm epsilons and alphas are read from the export,
not assumed. Weights come from `lc0 leela2onnx --onnx2pytorch` exports, extracted once to
an `.npz` of the graph's initializers (see `load_lc0_npz`).

    model = load_lc0_npz(path).cuda().eval()
    policy_logits, wdl = model(masks, values)     # lc0 planes as uint64 masks + values
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).float()


def _linear(w: np.ndarray, b: np.ndarray | None) -> nn.Linear:
    """ONNX MatMul weight [in, out] (+ bias) as an nn.Linear."""
    lin = nn.Linear(w.shape[0], w.shape[1], bias=b is not None)
    with torch.no_grad():
        lin.weight.copy_(_t(w.T))
        if b is not None:
            lin.bias.copy_(_t(b))
    return lin


def _layernorm(g: np.ndarray, b: np.ndarray, eps: np.ndarray) -> nn.LayerNorm:
    ln = nn.LayerNorm(g.shape[0], eps=float(np.asarray(eps).reshape(-1)[0]))
    with torch.no_grad():
        ln.weight.copy_(_t(g))
        ln.bias.copy_(_t(b))
    return ln


class _FFN(nn.Module):
    def __init__(self, w: dict, p: str, alpha: float):
        super().__init__()
        self.d1 = _linear(w[f"{p}/ffn/dense1/w/w"], w[f"{p}/ffn/dense1/b/w"])
        self.d2 = _linear(w[f"{p}/ffn/dense2/w/w"], w[f"{p}/ffn/dense2/b/w"])
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.alpha * self.d2(F.mish(self.d1(x)))


class _Smolgen(nn.Module):
    def __init__(self, w: dict, p: str, heads: int):
        super().__init__()
        self.compress = _linear(w[f"{p}/smolgen/compress/w"], None)
        self.d1 = _linear(w[f"{p}/smolgen/dense1/w/w"], w[f"{p}/smolgen/dense1/b/w"])
        self.ln1 = _layernorm(
            w[f"{p}/smolgen/ln1/gammas/w"],
            w[f"{p}/smolgen/ln1/betas/w"],
            w[f"{p}/smolgen/ln1/var_eps/w"],
        )
        self.d2 = _linear(w[f"{p}/smolgen/dense2/w/w"], w[f"{p}/smolgen/dense2/b/w"])
        self.ln2 = _layernorm(
            w[f"{p}/smolgen/ln2/gammas/w"],
            w[f"{p}/smolgen/ln2/betas/w"],
            w[f"{p}/smolgen/ln2/var_eps/w"],
        )
        self.heads = heads

    def forward(self, x: torch.Tensor, gen: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.compress(x).reshape(b, -1)
        h = self.ln1(F.silu(self.d1(h)))
        h = self.ln2(F.silu(self.d2(h)))
        return (h.view(b, self.heads, -1) @ gen).view(b, self.heads, 64, 64)


class _Encoder(nn.Module):
    def __init__(self, w: dict, p: str, heads: int, alpha: float):
        super().__init__()
        self.q = _linear(w[f"{p}/mha/Q/w/w"], w[f"{p}/mha/Q/b/w"])
        self.k = _linear(w[f"{p}/mha/K/w/w"], w[f"{p}/mha/K/b/w"])
        self.v = _linear(w[f"{p}/mha/V/w/w"], w[f"{p}/mha/V/b/w"])
        self.out = _linear(w[f"{p}/mha/out/dense/w/w"], w[f"{p}/mha/out/dense/b/w"])
        self.smolgen = _Smolgen(w, p, heads) if f"{p}/smolgen/compress/w" in w else None
        self.ln1 = _layernorm(
            w[f"{p}/ln1/gammas/w"], w[f"{p}/ln1/betas/w"], w[f"{p}/ln1/var_eps/w"]
        )
        self.ffn = _FFN(w, p, alpha)
        self.ln2 = _layernorm(
            w[f"{p}/ln2/gammas/w"], w[f"{p}/ln2/betas/w"], w[f"{p}/ln2/var_eps/w"]
        )
        self.heads = heads
        self.alpha = alpha

    def forward(self, x: torch.Tensor, gen: torch.Tensor | None) -> torch.Tensor:
        b, n, e = x.shape
        h = self.heads

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(b, n, h, e // h).transpose(1, 2)

        bias = self.smolgen(x, gen).to(x.dtype) if self.smolgen is not None else None
        a = F.scaled_dot_product_attention(
            split(self.q(x)), split(self.k(x)), split(self.v(x)), attn_mask=bias
        )
        a = a.transpose(1, 2).reshape(b, n, e)
        x = self.ln1(x + self.alpha * self.out(a))
        return self.ln2(self.ffn(x))


class Lc0AttentionNet(nn.Module):
    def __init__(self, w: dict[str, np.ndarray]):
        super().__init__()
        n_layers = sum(1 for k in w if k.endswith("/mha/Q/w/w") and k.startswith("/encoder"))
        heads = int(np.asarray(w["/const/encoder0/mha/shape"]).reshape(-1)[2])
        alpha = float(np.asarray(w["/encoder0/alpha*input/w"]).reshape(-1)[0])
        self.n_layers, self.heads = n_layers, heads

        self.pre = _linear(
            w["/attn_body/embedding/preprocess/matmul/w"],
            w["/attn_body/embedding/preprocess/add/w"],
        )
        self.emb = _linear(w["/attn_body/matmul/w"], w["/attn_body/add/w"])
        self.emb_ln = _layernorm(
            w["/attn_body/ln/gammas/w"], w["/attn_body/ln/betas/w"], w["/attn_body/ln/var_eps/w"]
        )
        self.register_buffer("mult_gate", _t(w["/ip_mul_gate/w"]))
        self.register_buffer("add_gate", _t(w["/ip_add_gate/w"]))
        emb_alpha = float(np.asarray(w["/attn_body/ffn/alpha/w"]).reshape(-1)[0])
        self.emb_ffn = _FFN(w, "/attn_body", emb_alpha)
        self.emb_ln2 = _layernorm(
            w["/attn_body/ln2/gammas/w"], w["/attn_body/ln2/betas/w"], w["/attn_body/ln2/var_eps/w"]
        )
        self.register_buffer(
            "smolgen_w", _t(w["/const/smolgen_w"]) if "/const/smolgen_w" in w else None
        )
        self.layers = nn.ModuleList(
            _Encoder(w, f"/encoder{i}", heads, alpha) for i in range(n_layers)
        )

        self.pol_dense = _linear(w["/policy/dense1/matmul/w"], w["/policy/dense1/add/w"])
        self.pol_q = _linear(w["/policy/Q/matmul/w"], w["/policy/Q/add/w"])
        self.pol_k = _linear(w["/policy/K/matmul/w"], w["/policy/K/add/w"])
        self.pol_scale = float(np.asarray(w["/policy/scale/w"]).reshape(-1)[0])
        self.pol_promo = _linear(w["/policy/promotion/matmul/w"], None)
        self.register_buffer(
            "policy_map", torch.from_numpy(w["/const/mapping_table"].astype(np.int64))
        )

        self.val_embed = _linear(w["/value/embed/matmul/w"], w["/value/embed/add/w"])
        self.val_d1 = _linear(w["/value/dense1/matmul/w"], w["/value/dense1/add/w"])
        self.val_d2 = _linear(w["/value/dense2/matmul/w"], w["/value/dense2/add/w"])
        self.register_buffer("bit_shifts", torch.arange(64, dtype=torch.int64), persistent=False)

    def planes(self, masks: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """int64[B, 112] masks (uint64 bits viewed as int64) + float[B, 112] -> [B, 64, 112]."""
        bits = (masks.unsqueeze(-1) >> self.bit_shifts) & 1  # [B, 112, 64]
        return (bits.to(values.dtype) * values.unsqueeze(-1)).transpose(1, 2)

    def forward(
        self, masks: torch.Tensor, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(policy logits [B, 1858], W/D/L probabilities [B, 3])."""
        x = self.planes(masks, values)
        b = x.shape[0]
        pos = self.pre(x[:, :, :12].reshape(b, 64 * 12)).view(b, 64, -1)
        x = F.mish(self.emb(torch.cat((x, pos), dim=-1)))
        x = self.emb_ln(x) * self.mult_gate + self.add_gate
        x = self.emb_ln2(self.emb_ffn(x))
        for layer in self.layers:
            x = layer(x, self.smolgen_w)

        # Policy
        p = F.mish(self.pol_dense(x))
        q, k = self.pol_q(p), self.pol_k(p)
        logits = (q @ k.transpose(1, 2)) * self.pol_scale  # [B, 64, 64]
        prom = self.pol_promo(k[:, 56:64, :]).transpose(1, 2)  # [B, 4, 8]
        prom = (prom[:, :3] + prom[:, 3:]).transpose(1, 2).reshape(b, 1, 24)
        sl = logits[:, 48:56, 56:64].reshape(b, 64, 1).expand(b, 64, 3).reshape(b, 8, 24)
        prom = (sl + prom).reshape(b, 3, 64)
        flat = torch.cat((logits, prom), dim=1).reshape(b, 67 * 64)
        policy = flat.index_select(1, self.policy_map)

        # Value
        v = F.mish(self.val_embed(x)).reshape(b, -1)
        v = self.val_d2(F.mish(self.val_d1(v)))
        return policy, torch.softmax(v.float(), dim=-1)


def load_lc0_npz(path: str | Path) -> Lc0AttentionNet:
    with np.load(path) as z:
        w = {k: z[k] for k in z.files}
    return Lc0AttentionNet(w)


def masks_to_tensor(masks: np.ndarray) -> torch.Tensor:
    """uint64 masks -> int64 tensor with the same bits."""
    return torch.from_numpy(np.ascontiguousarray(masks).view(np.int64))

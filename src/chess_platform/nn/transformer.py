"""64-square Chess Policy + Value Transformer (searchless single-pass architecture).

Inputs:
    board   uint8[B, 32]   nibble-packed canonical mover-POV board (nn/moves.py)
    flags   uint8[B]       (ep_file << 4) | castling_bits

Architecture:
    - Unpack 64 square tokens on device: piece embedding + broadcast castling + spatial
      en-passant embedding + learned 64-square positional embedding.
    - Pre-RMSNorm blocks:
        * Multi-head self-attention with learned 2D relative positional bias (`15x15`)
          and optional Lc0-style Smolgen dynamic board-conditioned attention bias.
        * SwiGLU feed-forward network.
      laid out as Prelude-Core-Coda: `n_prelude` unique blocks, then a core of `n_layers`
      unique blocks repeated `n_loops` times (weight-tied depth), then `n_coda` unique
      blocks. With `recall` the prelude output is re-injected into the core's state at
      every loop (input injection), so the loop count can vary at train and test time.
      The defaults (no prelude/coda, one loop) give a plain `n_layers`-deep stack.
    - Factored Attention Policy Head (`Q @ K^T / sqrt(d_pol)` -> 4096 base + 72 rank-8
      underpromotion logits = 4168 moves).
    - Attention-pooled HL-Gauss categorical Value Head (`value_bins` bins on [0, 1]).
    - Optional auxiliary Opponent-Reply Head (`4096` logits, training only, zero inference
      cost).

Checkpoints are plain `torch.save` dicts (loadable with `weights_only=True`):
    {"format": FORMAT, "arch": {...}, "state_dict": {...}, "meta": {...}}
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from .moves import (
    UNDERPROMO_FROM,
    UNDERPROMO_KIND,
    UNDERPROMO_TO,
    UNDERPROMO_TO_FILE,
)

FORMAT = "chess-platform/transformer/1"
RECALL_MODES = ("none", "add", "concat")
SMOLGEN_POOLS = ("flatten", "avg")
VALUE_BIN_MODES = ("linear", "logit")
LOGIT_BIN_SCALE = 4.0


def warp_wp(y: torch.Tensor, mode: str = "linear") -> torch.Tensor:
    """Map win probability in [0, 1] into HL-Gauss bin space [0, 1]."""
    yf = y.float()
    if mode == "linear":
        return yf
    if mode == "logit":
        p = yf.clamp(1e-5, 1.0 - 1e-5)
        z = torch.log(p / (1.0 - p))
        return 0.5 + 0.5 * torch.tanh(z / LOGIT_BIN_SCALE)
    raise ValueError(f"unknown value_bin_mode {mode!r}; expected one of {VALUE_BIN_MODES}")


def unwarp_wp(u: torch.Tensor, mode: str = "linear") -> torch.Tensor:
    """Inverse of `warp_wp`: map bin coordinate u in (0, 1) back to win probability."""
    uf = u.float()
    if mode == "linear":
        return uf
    if mode == "logit":
        x = (2.0 * uf - 1.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        return torch.sigmoid(LOGIT_BIN_SCALE * torch.atanh(x))
    raise ValueError(f"unknown value_bin_mode {mode!r}; expected one of {VALUE_BIN_MODES}")


@dataclass(frozen=True)
class TransformerConfig:
    d_model: int = 128
    n_layers: int = 7
    n_loops: int = 1  # >1 repeats the n_layers core n_loops times (weight-tied depth)
    n_prelude: int = 0  # unique blocks before the looped core
    n_coda: int = 0  # unique blocks after the looped core
    # Input injection of the prelude output into the core state at every loop:
    #   "none"   x continues from the previous loop (plain weight-tied loop)
    #   "add"    state starts at 0; each loop adds RMSNorm(e) before the core
    #   "concat" state starts at 0; each loop maps Linear([x; e]) -> d (Geiping et al. 2025)
    recall: str = "none"
    loop_emb: bool = True  # per-loop step embeddings (only when n_loops > 1)
    # Explicit block execution order (indices into the n_layers unique blocks), e.g.
    # (0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7) for a staged loop. Replaces the
    # n_loops cycle; with loop_emb, each step gets its own learned embedding.
    schedule: tuple[int, ...] = ()
    # Relaxed weight sharing: a block's 2nd, 3rd, ... visit adds its own zero-initialised
    # corrections to the shared weights (a fresh model equals the plain loop).
    #   relax_norm_bias  per-visit RMSNorm weight deltas and relative-position bias deltas
    #   relax_rank       per-visit rank-r LoRA on the Q and K projections (0 = off)
    #   relax_ffn_rank   per-visit rank-r LoRA on the FFN w12 and w3 projections (0 = off)
    relax_norm_bias: bool = False
    relax_rank: int = 0
    relax_ffn_rank: int = 0
    n_heads: int = 4
    d_ff: int = 192
    d_pol: int = 64
    value_bins: int = 64
    value_bin_mode: str = "linear"  # "linear" on [0, 1] or "logit" (higher tail resolution)
    val_queries: int = 1  # >1 enables multi-head attention value pooling
    smolgen_dim: int = 0  # >0 enables Lc0-style Smolgen / Chessformer GAB (e.g. 32, 64)
    smolgen_compress: int = 8
    smolgen_gen: int = 24
    smolgen_pool: str = "flatten"  # "flatten" (Lc0) or "avg" (Chessformer avg-pool GAB)
    use_reply_head: bool = True
    use_wdl_head: bool = False  # training-only auxiliary 3-class WDL head
    use_q_head: bool = False  # factored 64x64 + underpromo action-value Q(s, a) head
    residual_decay: bool = False  # learnable per-step per-channel residual decay (init 1.0)
    dropout: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransformerConfig:
        """Build a config from a checkpoint dict, ignoring unknown disabled flags."""
        known = {f.name for f in fields(cls)}
        unknown_active = {k: v for k, v in data.items() if k not in known and v}
        if unknown_active:
            raise ValueError(f"Unsupported checkpoint config fields: {unknown_active}")
        return cls(**{k: v for k, v in data.items() if k in known})

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {self.n_loops}")
        if self.n_prelude < 0 or self.n_coda < 0:
            raise ValueError("n_prelude and n_coda must be >= 0")
        if self.recall not in RECALL_MODES:
            raise ValueError(f"recall must be one of {RECALL_MODES}, got {self.recall!r}")
        if self.smolgen_pool not in SMOLGEN_POOLS:
            raise ValueError(
                f"smolgen_pool must be one of {SMOLGEN_POOLS}, got {self.smolgen_pool!r}"
            )
        if self.value_bin_mode not in VALUE_BIN_MODES:
            raise ValueError(
                f"value_bin_mode must be one of {VALUE_BIN_MODES}, got {self.value_bin_mode!r}"
            )
        if self.val_queries < 1 or self.d_model % self.val_queries != 0:
            raise ValueError(
                f"val_queries ({self.val_queries}) must be >= 1 and divide d_model ({self.d_model})"
            )
        if self.schedule:
            object.__setattr__(self, "schedule", tuple(int(i) for i in self.schedule))
            if self.n_loops != 1 or self.n_prelude or self.n_coda or self.recall != "none":
                raise ValueError("schedule replaces loops/prelude/coda/recall; leave them unset")
            if sorted(set(self.schedule)) != list(range(self.n_layers)):
                raise ValueError(
                    f"schedule must use each of the {self.n_layers} blocks, got {self.schedule}"
                )
        if self.relax_rank < 0 or self.relax_ffn_rank < 0:
            raise ValueError(
                f"relax_rank/relax_ffn_rank must be >= 0, got "
                f"{self.relax_rank}/{self.relax_ffn_rank}"
            )
        if (
            self.relax_norm_bias or self.relax_rank or self.relax_ffn_rank
        ) and max(self.block_visits()) < 2:
            raise ValueError("relaxed sharing needs a block that runs more than once")

    def block_visits(self) -> list[int]:
        """How many times each core block (`blocks[i]`) runs in one forward pass."""
        if self.schedule:
            return [self.schedule.count(i) for i in range(self.n_layers)]
        return [self.n_loops] * self.n_layers

    @property
    def effective_depth(self) -> int:
        if self.schedule:
            return len(self.schedule)
        return self.n_prelude + self.n_layers * self.n_loops + self.n_coda


def _make_rel_2d_index() -> torch.Tensor:
    """[64, 64] long tensor mapping (sq_i, sq_j) -> (dr + 7) * 15 + (df + 7) in 0..224."""
    idx = torch.arange(64, dtype=torch.long)
    ranks = idx // 8
    files = idx % 8
    dr = ranks[:, None] - ranks[None, :] + 7  # 0..14
    df = files[:, None] - files[None, :] + 7  # 0..14
    return dr * 15 + df


class SmolgenLayer(nn.Module):
    """Per-layer Lc0 Smolgen / Chessformer GAB head generating [B, n_heads, 64, 64] bias."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.gen = cfg.smolgen_gen
        self.pool = cfg.smolgen_pool
        if self.pool == "avg":
            self.compress = None
            self.fc1 = nn.Linear(cfg.d_model, cfg.smolgen_dim)
        else:
            self.compress = nn.Linear(cfg.d_model, cfg.smolgen_compress, bias=False)
            self.fc1 = nn.Linear(64 * cfg.smolgen_compress, cfg.smolgen_dim)
        self.norm1 = nn.RMSNorm(cfg.smolgen_dim)
        self.fc2 = nn.Linear(cfg.smolgen_dim, cfg.n_heads * cfg.smolgen_gen)
        self.norm2 = nn.RMSNorm(cfg.smolgen_gen)

    def forward(self, x: torch.Tensor, shared_out: nn.Linear) -> torch.Tensor:
        b = x.shape[0]
        if self.compress is None:
            h = x.mean(dim=1)
        else:
            h = self.compress(x).reshape(b, -1)
        h = self.norm1(F.silu(self.fc1(h)))
        h = self.norm2(F.silu(self.fc2(h)).view(b, self.n_heads, self.gen))
        return shared_out(h).view(b, self.n_heads, 64, 64)


class ChessBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig, visits: int = 1):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.d_model = cfg.d_model
        # Corrections for visits 2..visits (visit 1 uses the shared weights as they are).
        extra = visits - 1
        self.relax_norm_bias = cfg.relax_norm_bias and extra > 0
        self.relax_rank = cfg.relax_rank if extra > 0 else 0
        self.relax_ffn_rank = cfg.relax_ffn_rank if extra > 0 else 0
        self.n_extra = (
            extra if (self.relax_norm_bias or self.relax_rank or self.relax_ffn_rank) else 0
        )
        if self.relax_norm_bias:
            self.relax_norm1 = nn.Parameter(torch.zeros(extra, cfg.d_model))
            self.relax_norm2 = nn.Parameter(torch.zeros(extra, cfg.d_model))
            self.relax_rel_bias = nn.Parameter(torch.zeros(extra, cfg.n_heads, 225))
        if self.relax_rank:
            r, d = self.relax_rank, cfg.d_model
            self.relax_lora_qa = nn.Parameter(torch.randn(extra, d, r) * d**-0.5)
            self.relax_lora_qb = nn.Parameter(torch.zeros(extra, r, d))
            self.relax_lora_ka = nn.Parameter(torch.randn(extra, d, r) * d**-0.5)
            self.relax_lora_kb = nn.Parameter(torch.zeros(extra, r, d))
        if self.relax_ffn_rank:
            rf, d, df = self.relax_ffn_rank, cfg.d_model, cfg.d_ff
            self.relax_lora_w12a = nn.Parameter(torch.randn(extra, d, rf) * d**-0.5)
            self.relax_lora_w12b = nn.Parameter(torch.zeros(extra, rf, 2 * df))
            self.relax_lora_w3a = nn.Parameter(torch.randn(extra, df, rf) * df**-0.5)
            self.relax_lora_w3b = nn.Parameter(torch.zeros(extra, rf, d))

        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(cfg.n_heads, 225))
        self.smolgen = SmolgenLayer(cfg) if cfg.smolgen_dim > 0 else None

        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rel_index: torch.Tensor,
        smolgen_out: nn.Linear | None = None,
        visit: int = 0,
    ) -> torch.Tensor:
        b = x.shape[0]
        # visit 0 is the shared weights; later visits index the relax_* corrections
        j = min(visit, self.n_extra) - 1  # >= 0 only when a correction applies
        if j >= 0 and self.relax_norm_bias:
            h = F.rms_norm(
                x, (self.d_model,), self.norm1.weight + self.relax_norm1[j], self.norm1.eps
            )
        else:
            h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        if j >= 0 and self.relax_rank:
            q = q + (h @ self.relax_lora_qa[j]) @ self.relax_lora_qb[j]
            k = k + (h @ self.relax_lora_ka[j]) @ self.relax_lora_kb[j]
        q = q.view(b, 64, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, 64, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, 64, self.n_heads, self.head_dim).transpose(1, 2)

        rel_bias = self.rel_bias
        if j >= 0 and self.relax_norm_bias:
            rel_bias = rel_bias + self.relax_rel_bias[j]
        bias = rel_bias[:, rel_index].unsqueeze(0)  # [1, H, 64, 64]
        if self.smolgen is not None and smolgen_out is not None:
            bias = bias + self.smolgen(h, smolgen_out)

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias.to(q.dtype),
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).contiguous().view(b, 64, -1)
        x = x + self.proj(attn)

        if j >= 0 and self.relax_norm_bias:
            h2 = F.rms_norm(
                x, (self.d_model,), self.norm2.weight + self.relax_norm2[j], self.norm2.eps
            )
        else:
            h2 = self.norm2(x)
        w12_out = self.w12(h2)
        if j >= 0 and self.relax_ffn_rank:
            w12_out = w12_out + (h2 @ self.relax_lora_w12a[j]) @ self.relax_lora_w12b[j]
        gate, up = w12_out.chunk(2, dim=-1)
        ffn_mid = F.silu(gate) * up
        ffn_out = self.w3(ffn_mid)
        if j >= 0 and self.relax_ffn_rank:
            ffn_out = ffn_out + (ffn_mid @ self.relax_lora_w3a[j]) @ self.relax_lora_w3b[j]
        x = x + ffn_out
        return x


class ChessTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig | None = None):
        super().__init__()
        self.cfg = cfg or TransformerConfig()
        c = self.cfg

        # Input stem
        self.piece_emb = nn.Embedding(13, c.d_model)
        self.castling_proj = nn.Linear(4, c.d_model, bias=False)
        self.ep_emb = nn.Parameter(torch.zeros(c.d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, 64, c.d_model) * 0.02)

        # Shared buffers
        self.register_buffer("rel_index", _make_rel_2d_index(), persistent=False)
        self.register_buffer("up_from", torch.from_numpy(UNDERPROMO_FROM), persistent=False)
        self.register_buffer("up_to", torch.from_numpy(UNDERPROMO_TO), persistent=False)
        self.register_buffer("up_file", torch.from_numpy(UNDERPROMO_TO_FILE), persistent=False)
        self.register_buffer("up_kind", torch.from_numpy(UNDERPROMO_KIND), persistent=False)
        u_centers = (torch.arange(c.value_bins, dtype=torch.float32) + 0.5) / c.value_bins
        self.register_buffer("u_centers", u_centers, persistent=False)
        self.register_buffer(
            "bin_centers", unwarp_wp(u_centers, c.value_bin_mode), persistent=False
        )

        # Backbone
        self.smolgen_out = (
            nn.Linear(c.smolgen_gen, 64 * 64, bias=False) if c.smolgen_dim > 0 else None
        )
        # `blocks` is the (looped) core; the name predates Prelude-Core-Coda and is kept
        # so older checkpoints load unchanged.
        self.prelude = nn.ModuleList([ChessBlock(c) for _ in range(c.n_prelude)])
        self.blocks = nn.ModuleList([ChessBlock(c, visits=n) for n in c.block_visits()])
        self.coda = nn.ModuleList([ChessBlock(c) for _ in range(c.n_coda)])
        self.loop_emb = (
            nn.Parameter(torch.zeros(c.n_loops, 1, c.d_model))
            if c.n_loops > 1 and c.loop_emb
            else None
        )
        self.step_emb = (
            nn.Parameter(torch.zeros(len(c.schedule), 1, c.d_model))
            if c.schedule and c.loop_emb
            else None
        )
        self.step_decay = (
            nn.Parameter(torch.ones(c.effective_depth, 1, c.d_model))
            if c.residual_decay
            else None
        )
        self.recall_norm = nn.RMSNorm(c.d_model) if c.recall == "add" else None
        self.recall_adapter = (
            nn.Linear(2 * c.d_model, c.d_model, bias=False) if c.recall == "concat" else None
        )
        self.norm_out = nn.RMSNorm(c.d_model)

        # Factored Attention Policy Head (4096 base + 72 underpromotions = 4168)
        self.pol_q = nn.Linear(c.d_model, c.d_pol, bias=False)
        self.pol_k = nn.Linear(c.d_model, c.d_pol, bias=False)
        self.pol_promo = nn.Linear(c.d_pol, 3, bias=True)
        self._pol_scale = c.d_pol**-0.5

        # Attention-pooled HL-Gauss Value Head
        self.val_pool = nn.Linear(c.d_model, c.val_queries, bias=False)
        self.val_proj = (
            nn.Linear(c.d_model, c.d_model, bias=False) if c.val_queries > 1 else None
        )
        self.val_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.value_bins),
        )
        self.wdl_head = nn.Linear(c.d_model, 3) if c.use_wdl_head else None

        # Optional Factored Action-Value Q(s, a) Head (4096 base + 72 underpromotions = 4168)
        if c.use_q_head:
            self.q_q = nn.Linear(c.d_model, c.d_pol, bias=False)
            self.q_k = nn.Linear(c.d_model, c.d_pol, bias=False)
            self.q_promo = nn.Linear(c.d_pol, 3, bias=True)
        else:
            self.q_q = None
            self.q_k = None
            self.q_promo = None

        # Optional Auxiliary Opponent-Reply Head (training only)
        if c.use_reply_head:
            self.rep_q = nn.Linear(c.d_model, c.d_pol, bias=False)
            self.rep_k = nn.Linear(c.d_model, c.d_pol, bias=False)
        else:
            self.rep_q = None
            self.rep_k = None

        self._init_weights()
        # Activation checkpointing (training-time memory knob, not part of the config):
        # recompute each block's activations in backward instead of storing them.
        self.grad_ckpt = False

    def _block(self, blk: nn.Module, x: torch.Tensor, visit: int = 0) -> torch.Tensor:
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                blk, x, self.rel_index, self.smolgen_out, visit, use_reentrant=False
            )
        return blk(x, self.rel_index, self.smolgen_out, visit)

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        # Scale residual output projections by 1/sqrt(2 * effective_depth) for stable init
        scale = (2.0 * self.cfg.effective_depth) ** -0.5
        for blk in (*self.prelude, *self.blocks, *self.coda):
            blk.proj.weight.data.mul_(scale)
            blk.w3.weight.data.mul_(scale)
        if self.recall_adapter is not None:
            # Start as x + e (identity on both halves) plus the usual small noise
            d = self.cfg.d_model
            eye = torch.eye(d)
            with torch.no_grad():
                self.recall_adapter.weight.add_(torch.cat((eye, eye), dim=1))

    def _embed(self, board: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
        # Unpack uint8[B, 32] nibbles -> long[B, 64] on device
        b = board.shape[0]
        low = (board & 0x0F).long()
        high = (board >> 4).long()
        codes = torch.stack((low, high), dim=-1).reshape(b, 64)

        x = self.piece_emb(codes) + self.pos_emb

        # Broadcast 4 castling bits
        f = flags.long()
        castling = torch.stack(
            [(f & 1), ((f >> 1) & 1), ((f >> 2) & 1), ((f >> 3) & 1)], dim=-1
        ).to(x.dtype)
        x = x + self.castling_proj(castling).unsqueeze(1)

        # Spatial en-passant indicator on rank 6 (squares 40..47) when ep_file < 8
        # Unconditional (no `.any()` branch) so torch.compile stays graph-break free.
        ep_file = f >> 4  # 0..7 or 8 (NO_EP)
        has_ep = ep_file < 8
        ep_idx = torch.where(has_ep, 40 + ep_file, torch.zeros_like(ep_file))
        ep_mask = F.one_hot(ep_idx, 64).to(x.dtype) * has_ep[:, None].to(x.dtype)
        x = x + ep_mask.unsqueeze(-1) * self.ep_emb.to(x.dtype)
        return x

    def forward(
        self,
        board: torch.Tensor,
        flags: torch.Tensor,
        *,
        return_reply: bool = False,
        return_aux: bool = False,
        loops: int | None = None,
        detach_value_trunk: bool = False,
        detach_q_trunk: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]
    ):
        """Forward pass.

        Returns `(policy_logits [B, 4168], value_logits [B, value_bins])`, a 3-tuple with
        `reply_logits [B, 4096]` when `return_reply=True`, or `(policy, value, aux_dict)`
        when `return_aux=True` (containing enabled `"reply"`, `"wdl"`, and/or `"q"` logits).
        """
        x = self._embed(board, flags)
        step_idx = 0
        for blk in self.prelude:
            if self.step_decay is not None:
                x = x * self.step_decay[min(step_idx, self.step_decay.shape[0] - 1)]
            x = self._block(blk, x)
            step_idx += 1

        if self.cfg.schedule:
            if loops is not None:
                raise ValueError("loops override is not supported with a block schedule")
            seen = [0] * len(self.blocks)
            for step, blk_idx in enumerate(self.cfg.schedule):
                if self.step_decay is not None:
                    x = x * self.step_decay[min(step_idx, self.step_decay.shape[0] - 1)]
                if self.step_emb is not None:
                    x = x + self.step_emb[step]
                x = self._block(self.blocks[blk_idx], x, seen[blk_idx])
                seen[blk_idx] += 1
                step_idx += 1
            n_loops = 0  # the schedule replaces the core loop below
        else:
            n_loops = self.cfg.n_loops if loops is None else loops
        e = x
        if self.recall_norm is not None:
            e = self.recall_norm(e)
        if self.cfg.recall != "none":
            x = torch.zeros_like(e)
        for loop_idx in range(n_loops):
            if self.recall_norm is not None:
                x = x + e
            elif self.recall_adapter is not None:
                x = self.recall_adapter(torch.cat((x, e), dim=-1))
            if self.loop_emb is not None:
                emb_idx = min(loop_idx, self.loop_emb.shape[0] - 1)
                x = x + self.loop_emb[emb_idx]
            for blk in self.blocks:
                if self.step_decay is not None:
                    x = x * self.step_decay[min(step_idx, self.step_decay.shape[0] - 1)]
                x = self._block(blk, x, loop_idx)
                step_idx += 1

        for blk in self.coda:
            if self.step_decay is not None:
                x = x * self.step_decay[min(step_idx, self.step_decay.shape[0] - 1)]
            x = self._block(blk, x)
            step_idx += 1
        h = self.norm_out(x)

        # Policy head
        q = self.pol_q(h)
        k = self.pol_k(h)
        base = torch.matmul(q, k.transpose(-2, -1)) * self._pol_scale  # [B, 64, 64]
        promo_bias = self.pol_promo(k[:, 56:64, :])  # [B, 8, 3]
        underpromo = base[:, self.up_from, self.up_to] + promo_bias[:, self.up_file, self.up_kind]
        policy_logits = torch.cat((base.reshape(h.shape[0], 4096), underpromo), dim=-1)

        # Value head (single- or multi-query attention pooling over 64 squares)
        h_val = h.detach() if detach_value_trunk else h
        pool_w = F.softmax(self.val_pool(h_val), dim=1)  # [B, 64, Q]
        if self.val_proj is None:
            pooled = (h_val * pool_w).sum(dim=1)
        else:
            nq = self.cfg.val_queries
            hd = self.cfg.d_model // nq
            val_v = self.val_proj(h_val).view(h_val.shape[0], 64, nq, hd)
            pooled = (val_v * pool_w.unsqueeze(-1)).sum(dim=1).reshape(
                h_val.shape[0], self.cfg.d_model
            )
        value_logits = self.val_head(pooled)

        if return_aux:
            aux: dict[str, torch.Tensor] = {}
            if return_reply and self.rep_q is not None and self.rep_k is not None:
                rq = self.rep_q(h)
                rk = self.rep_k(h)
                aux["reply"] = (torch.matmul(rq, rk.transpose(-2, -1)) * self._pol_scale).reshape(
                    h.shape[0], 4096
                )
            if self.wdl_head is not None:
                aux["wdl"] = self.wdl_head(pooled)
            if self.q_q is not None and self.q_k is not None and self.q_promo is not None:
                h_q = h.detach() if detach_q_trunk else h
                qq = self.q_q(h_q)
                qk = self.q_k(h_q)
                q_base = torch.matmul(qq, qk.transpose(-2, -1)) * self._pol_scale
                q_p = self.q_promo(qk[:, 56:64, :])
                q_up = q_base[:, self.up_from, self.up_to] + q_p[:, self.up_file, self.up_kind]
                aux["q"] = torch.cat((q_base.reshape(h.shape[0], 4096), q_up), dim=-1)
            return policy_logits, value_logits, aux

        if return_reply:
            if self.rep_q is None or self.rep_k is None:
                raise RuntimeError("reply head disabled in TransformerConfig")
            rq = self.rep_q(h)
            rk = self.rep_k(h)
            reply_logits = (torch.matmul(rq, rk.transpose(-2, -1)) * self._pol_scale).reshape(
                h.shape[0], 4096
            )
            return policy_logits, value_logits, reply_logits

        return policy_logits, value_logits

    def expected_value(self, value_logits: torch.Tensor) -> torch.Tensor:
        """[B, value_bins] logits -> [B] expected win probability in [0, 1]."""
        probs = F.softmax(value_logits.float(), dim=-1)
        return (probs * self.bin_centers).sum(dim=-1)

    def expected_score_warped(self, value_logits: torch.Tensor) -> torch.Tensor:
        """[B, value_bins] logits -> [B] expected score in bin space [0, 1] (tail-stretched)."""
        probs = F.softmax(value_logits.float(), dim=-1)
        return (probs * self.u_centers).sum(dim=-1)


def count_params(model: ChessTransformer, *, inference_only: bool = False) -> int:
    """Count trainable parameters (optionally excluding training-only reply/WDL heads)."""
    total = 0
    for name, p in model.named_parameters():
        if inference_only and (
            name.startswith("rep_q.") or name.startswith("rep_k.") or name.startswith("wdl_head.")
        ):
            continue
        total += p.numel()
    return total


def hl_gauss_target(
    y: torch.Tensor,
    num_bins: int = 64,
    sigma_bins: float = 0.75,
    mode: str = "linear",
) -> torch.Tensor:
    """HL-Gauss categorical target distribution over `num_bins` bins (linear or logit-warped).

    `y` is [B] win probabilities in [0, 1]. Returns [B, num_bins] probabilities summing to 1.
    """
    u = warp_wp(y, mode)
    sigma = sigma_bins / num_bins
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=y.device, dtype=torch.float32)
    z = (edges[None, :] - u[:, None]) / (sigma * (2.0**0.5))
    cdf = 0.5 * (1.0 + torch.erf(z))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-7)
    return probs / probs.sum(dim=-1, keepdim=True)


def save_checkpoint(model: ChessTransformer, path: Path, **meta: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Handle torch.compile wrapper transparently
    raw = getattr(model, "_orig_mod", model)
    payload = {
        "format": FORMAT,
        "arch": asdict(raw.cfg),
        "state_dict": raw.state_dict(),
        "meta": meta,
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path, device: str | torch.device = "cpu"
) -> tuple[ChessTransformer, dict[str, Any]]:
    """Load a `ChessTransformer` checkpoint (standard or bit-packed `quant_v1`) on `device`."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a {FORMAT} checkpoint")
    if payload.get("format") == "quant_v1":
        from .quant import load_quantized_payload

        return load_quantized_payload(payload, device)
    if payload.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} checkpoint")
    cfg = TransformerConfig.from_dict(payload["arch"])
    model = ChessTransformer(cfg)
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload.get("meta", {})

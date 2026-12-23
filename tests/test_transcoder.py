"""Unit tests for M1 Cross-Loop Transcoders (CLTs) and visit-multiplexing analysis."""

from __future__ import annotations

import torch

from chess_platform.eval.transcoder import (
    TranscoderConfig,
    analyze_visit_multiplexing,
    capture_ffn_io,
    train_transcoder,
)
from chess_platform.nn.transformer import ChessTransformer, TransformerConfig


def _tiny_looped(seed: int = 0) -> ChessTransformer:
    torch.manual_seed(seed)
    cfg = TransformerConfig(
        d_model=24,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        d_pol=16,
        n_loops=3,
        relax_norm_bias=True,
        relax_ffn_rank=4,
        residual_decay=True,
    )
    return ChessTransformer(cfg)


def test_capture_ffn_io_exact_across_visits():
    model = _tiny_looped(0)
    b = torch.zeros((4, 32), dtype=torch.uint8)
    f = torch.zeros(4, dtype=torch.uint8)

    x_in, y_out = capture_ffn_io(model, b, f, block_idx=1, device=torch.device("cpu"))
    assert x_in.shape == (3, 4, 64, 24)
    assert y_out.shape == (3, 4, 64, 24)
    # Visits differ because of looping + relax_ffn_rank + residual_decay
    assert not torch.allclose(x_in[0], x_in[1])
    assert not torch.allclose(y_out[0], y_out[2])


def test_clt_trains_reduces_fvu_and_separates_multiplexed_vs_shared():
    device = torch.device("cpu")
    model = _tiny_looped(1).to(device)
    torch.manual_seed(1)
    # 12 synthetic boards
    b = torch.randint(0, 12, (12, 32), dtype=torch.uint8)
    f = torch.zeros(12, dtype=torch.uint8)

    x_in, y_out = capture_ffn_io(model, b, f, block_idx=0, device=device)
    cfg = TranscoderConfig(d_model=24, n_features=96, k=8, aux_k=16, n_visits=3, block_idx=0)
    clt, hist = train_transcoder(
        x_in[:, :8], y_out[:, :8], cfg, device=device, steps=80, batch_size=256, lr=5e-3, seed=0
    )
    # Decoder rows must stay unit-norm
    norms = clt.w_dec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    # Training must clearly lower FVU
    assert hist[-1]["fvu"] < hist[0]["fvu"]

    metrics = analyze_visit_multiplexing(clt, x_in[:, 8:], y_out[:, 8:], device=device)
    assert metrics["n_visits"] == 3
    assert len(metrics["per_visit_r2"]) == 3
    assert all(l0 <= cfg.k + 1e-4 for l0 in metrics["per_visit_l0"])
    assert 0.0 <= metrics["mean_visit_entropy"] <= 1.0
    jmat = metrics["token_jaccard_matrix"]
    assert len(jmat) == 3 and jmat[0][0] == 1.0 and jmat[0][1] == jmat[1][0]


def test_multiplexing_metric_detects_pure_visit_specialists():
    # Construct synthetic disjoint-subspace inputs across 3 visits so features MUST specialize
    torch.manual_seed(42)
    d = 12
    v_cnt, n_b, n_sq = 3, 6, 64
    x = torch.zeros((v_cnt, n_b, n_sq, d))
    y = torch.zeros((v_cnt, n_b, n_sq, d))
    for v in range(v_cnt):
        sl = slice(v * 4, (v + 1) * 4)
        vals = torch.randn(n_b, n_sq, 4).abs() + 0.5
        x[v, :, :, sl] = vals
        y[v, :, :, sl] = vals * 2.0

    cfg = TranscoderConfig(d_model=d, n_features=24, k=4, aux_k=8, n_visits=v_cnt)
    clt, _ = train_transcoder(
        x[:, :4], y[:, :4], cfg, device=torch.device("cpu"), steps=150, batch_size=256, lr=1e-2
    )
    metrics = analyze_visit_multiplexing(clt, x[:, 4:], y[:, 4:], device=torch.device("cpu"))
    assert all(r2 > 0.85 for r2 in metrics["per_visit_r2"])
    # Disjoint subspaces -> low visit entropy, high specialist fraction, tiny cross-visit Jaccard
    assert metrics["mean_visit_entropy"] < 0.35
    assert metrics["specialist_frac"] > 0.70
    assert metrics["token_jaccard_matrix"][0][1] < 0.15

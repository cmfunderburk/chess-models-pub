"""Tests for bit-packed INT8 / INT6 / INT4 checkpoints and CPU INT8 acceleration."""

from __future__ import annotations

import chess
import numpy as np
import pytest
import torch

from chess_platform.engines.base import Limits
from chess_platform.engines.registry import make_engine
from chess_platform.nn.quant import (
    accelerate_cpu_int8,
    dequantize_tensor_packed,
    pack_signed_bits,
    quantize_tensor_packed,
    save_quantized_checkpoint,
    unpack_signed_bits,
)
from chess_platform.nn.transformer import (
    ChessTransformer,
    TransformerConfig,
    load_checkpoint,
    save_checkpoint,
)


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("n", [1, 3, 4, 5, 7, 63, 64, 65, 257])
def test_bit_pack_unpack_exact_roundtrip(bits: int, n: int):
    rng = np.random.default_rng(bits * 1000 + n)
    qmax = (1 << (bits - 1)) - 1
    q = rng.integers(-qmax, qmax + 1, size=n, dtype=np.int8)
    packed = pack_signed_bits(q, bits)
    unpacked = unpack_signed_bits(packed, n, bits)
    assert np.array_equal(unpacked, q)
    # Verify exact byte budget
    if bits == 8:
        assert len(packed) == n
    elif bits == 4:
        assert len(packed) == (n + 1) // 2
    elif bits == 6:
        assert len(packed) == ((n + 3) // 4) * 3


def test_quantize_dequantize_error_monotone_in_bits():
    torch.manual_seed(0)
    w = torch.randn(128, 256) * 0.1
    errs = {}
    for bits in (8, 6, 4):
        entry = quantize_tensor_packed(w, bits=bits, group_size=64)
        w_hat = dequantize_tensor_packed(entry)
        assert w_hat.shape == w.shape
        errs[bits] = float((w - w_hat).abs().mean().item())
    assert errs[8] < errs[6] < errs[4] < 0.02


def test_save_load_quantized_checkpoint_and_int8_cpu_engine(tmp_path):
    torch.manual_seed(7)
    cfg = TransformerConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=96,
        d_pol=32,
        n_loops=2,
        relax_norm_bias=True,
        relax_ffn_rank=4,
        residual_decay=True,
        val_queries=4,
        value_bin_mode="logit",
        use_wdl_head=True,
        use_q_head=True,
    )
    model = ChessTransformer(cfg).eval()
    fp32_path = tmp_path / "model_fp32.pt"
    q6_path = tmp_path / "model_int6.pt"
    save_checkpoint(model, fp32_path, name="tiny-lp")
    save_quantized_checkpoint(model, q6_path, bits=6, group_size=64, meta={"name": "tiny-lp"})

    # Packed INT6 checkpoint must be dramatically smaller than FP32 on disk
    assert q6_path.stat().st_size < 0.35 * fp32_path.stat().st_size

    # Transparent load via load_checkpoint
    q_model, q_meta = load_checkpoint(q6_path, "cpu")
    assert q_meta["quant"]["bits"] == 6
    assert q_model.cfg.use_q_head is True
    assert q_model.cfg.use_reply_head is False

    b = torch.zeros((2, 32), dtype=torch.uint8)
    f = torch.zeros(2, dtype=torch.uint8)
    with torch.inference_mode():
        p0, v0, aux0 = model(b, f, return_aux=True)
        p1, v1, aux1 = q_model(b, f, return_aux=True)
        assert (p0 - p1).abs().max().item() < 0.15
        assert (aux0["q"] - aux1["q"]).abs().max().item() < 0.15
        assert (model.expected_value(v0) - q_model.expected_value(v1)).abs().max().item() < 0.02

        # Dynamic INT8 CPU runtime works end-to-end on unpacked INT6 model
        fast = accelerate_cpu_int8(q_model)
        p2, v2, aux2 = fast(b, f, return_aux=True)
        assert p2.shape == p0.shape and aux2["q"].shape == aux0["q"].shape
        assert (p1 - p2).abs().max().item() < 0.25

    # Playable directly through engine registry with int8_cpu=1 + q_blend + nodes
    eng = make_engine(
        f"transformer:path={q6_path},device=cpu,int8_cpu=1,q_blend=0.25,q_top_k=5"
    )
    board = chess.Board()
    mv = eng.choose(board, Limits(movetime=0.1))
    assert mv in board.legal_moves
    assert "int8" in eng.name

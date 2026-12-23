"""Bit-packed INT8 / INT6 / INT4 checkpoint quantization and fast CPU INT8 runtime.

Produces compact, runnable `.pt` checkpoints (`format="quant_v1"`) that pack 2D+ weight
matrices down to their exact bit-width:
- `INT8`: 1.00 byte/param (`int8` raw storage)
- `INT6`: 0.75 bytes/param (4 signed 6-bit values packed into 3 `uint8` bytes)
- `INT4`: 0.50 bytes/param (2 signed 4-bit values packed into 1 `uint8` byte)

Small 1D parameters (norms, biases, embeddings, residual decays) and per-group scales are
stored in `float16`. Training-only heads (`rep_q`, `rep_k`, `wdl_head`) are stripped by
default (`inference_only=True`).

`nn.transformer.load_checkpoint()` transparently unpacks `quant_v1` checkpoints into a
standard `ChessTransformer`, and `accelerate_cpu_int8()` converts its `nn.Linear` layers to
FBGEMM dynamic `INT8` kernels for faster single-threaded CPU play.

CLI usage:
    uv run python -m chess_platform.nn.quant data/models/lp3.5m-6x256x4.pt \\
        --bits 6 --group-size 64 --out data/models/lp3.5m-6x256x4-int6.pt
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .transformer import ChessTransformer, TransformerConfig, count_params, load_checkpoint

QUANT_FORMAT = "quant_v1"
TRAINING_ONLY_PREFIXES = ("rep_q.", "rep_k.", "wdl_head.")


def pack_signed_bits(q: np.ndarray, bits: int) -> np.ndarray:
    """Bit-pack a flat signed integer array `q` (in `[-(2^(b-1)-1), 2^(b-1)-1]`) into `uint8`."""
    if bits not in (4, 6, 8):
        raise ValueError(f"bits must be 4, 6, or 8, got {bits}")
    flat = np.asarray(q, dtype=np.int16).reshape(-1)
    if bits == 8:
        return flat.astype(np.int8).view(np.uint8)

    offset = 1 << (bits - 1)  # map signed [-2^(b-1)..2^(b-1)-1] -> unsigned [0..2^b-1]
    u = (flat + offset).astype(np.uint8)
    if bits == 4:
        if len(u) % 2:
            u = np.pad(u, (0, 1))
        return ((u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)).astype(np.uint8)

    # bits == 6: 4 values (24 bits) -> 3 uint8 bytes
    rem = len(u) % 4
    if rem:
        u = np.pad(u, (0, 4 - rem))
    v0 = u[0::4] & 0x3F
    v1 = u[1::4] & 0x3F
    v2 = u[2::4] & 0x3F
    v3 = u[3::4] & 0x3F
    out = np.empty((len(u) // 4) * 3, dtype=np.uint8)
    out[0::3] = v0 | ((v1 & 0x03) << 6)
    out[1::3] = (v1 >> 2) | ((v2 & 0x0F) << 4)
    out[2::3] = (v2 >> 4) | (v3 << 2)
    return out


def unpack_signed_bits(packed: np.ndarray, n_elems: int, bits: int) -> np.ndarray:
    """Unpack `uint8` bytes produced by `pack_signed_bits` back into `int8[n_elems]`."""
    if bits not in (4, 6, 8):
        raise ValueError(f"bits must be 4, 6, or 8, got {bits}")
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if bits == 8:
        return raw.view(np.int8)[:n_elems].copy()

    offset = 1 << (bits - 1)
    if bits == 4:
        out = np.empty(len(raw) * 2, dtype=np.int16)
        out[0::2] = raw & 0x0F
        out[1::2] = (raw >> 4) & 0x0F
        return (out[:n_elems] - offset).astype(np.int8)

    # bits == 6: 3 uint8 bytes -> 4 values
    b0 = raw[0::3].astype(np.int16)
    b1 = raw[1::3].astype(np.int16)
    b2 = raw[2::3].astype(np.int16)
    out = np.empty((len(raw) // 3) * 4, dtype=np.int16)
    out[0::4] = b0 & 0x3F
    out[1::4] = (b0 >> 6) | ((b1 & 0x0F) << 2)
    out[2::4] = (b1 >> 4) | ((b2 & 0x03) << 4)
    out[3::4] = (b2 >> 2) & 0x3F
    return (out[:n_elems] - offset).astype(np.int8)


def quantize_tensor_packed(
    w: torch.Tensor,
    *,
    bits: int = 6,
    group_size: int = 64,
) -> dict[str, Any]:
    """Symmetric group-wise quantization + bit-packing for a 2D+ weight tensor."""
    w_f = w.detach().float().cpu()
    shape = tuple(w_f.shape)
    flat = w_f.reshape(-1)
    n = flat.numel()
    gs = n if group_size <= 0 else min(group_size, n)
    pad = (gs - (n % gs)) % gs
    if pad:
        flat_pad = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
    else:
        flat_pad = flat
    groups = flat_pad.view(-1, gs)
    qmax = float((1 << (bits - 1)) - 1)
    scales = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.round(groups / scales).clamp(-qmax, qmax).to(torch.int16).reshape(-1)[:n]
    packed = pack_signed_bits(q.numpy(), bits)
    return {
        "shape": list(shape),
        "bits": bits,
        "group_size": gs,
        "scales": scales.squeeze(-1).to(torch.float16),
        "packed": torch.from_numpy(packed),
    }


def dequantize_tensor_packed(entry: dict[str, Any]) -> torch.Tensor:
    """Unpack and dequantize one `quantize_tensor_packed` entry back to float32."""
    shape = tuple(entry["shape"])
    bits = int(entry["bits"])
    gs = int(entry["group_size"])
    scales = entry["scales"].float()  # [n_groups]
    n = int(np.prod(shape))
    q_i8 = unpack_signed_bits(entry["packed"].numpy(), n, bits)
    q_f = torch.from_numpy(q_i8.astype(np.float32))
    pad = (gs - (n % gs)) % gs
    if pad:
        q_f = torch.cat([q_f, torch.zeros(pad, dtype=torch.float32)])
    deq = (q_f.view(-1, gs) * scales.unsqueeze(-1)).reshape(-1)[:n]
    return deq.view(shape)


def _should_quantize(name: str, tensor: torch.Tensor, min_numel: int) -> bool:
    if tensor.ndim < 2 or tensor.numel() < min_numel:
        return False
    # Keep tiny embeddings / promo heads in fp16; quantize dense projections & LoRA factors
    if name.startswith(("piece_emb.", "sq_emb.", "castling_emb.", "ep_emb.")):
        return False
    return True


def quantize_model_dict(
    model: ChessTransformer,
    *,
    bits: int = 6,
    group_size: int = 64,
    inference_only: bool = True,
    min_numel: int = 2048,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize `ChessTransformer` into a compact `quant_v1` checkpoint dictionary."""
    q_tensors: dict[str, dict[str, Any]] = {}
    fp16_tensors: dict[str, torch.Tensor] = {}
    q_params = 0
    fp16_params = 0

    for name, tensor in model.state_dict().items():
        if inference_only and name.startswith(TRAINING_ONLY_PREFIXES):
            continue
        if tensor.is_floating_point() and _should_quantize(name, tensor, min_numel):
            q_tensors[name] = quantize_tensor_packed(tensor, bits=bits, group_size=group_size)
            q_params += tensor.numel()
        else:
            fp16_tensors[name] = (
                tensor.detach().cpu().to(torch.float16)
                if tensor.is_floating_point()
                else tensor.detach().cpu()
            )
            fp16_params += tensor.numel()

    cfg_dict = asdict(model.cfg)
    if inference_only:
        cfg_dict["use_reply_head"] = False
        cfg_dict["use_wdl_head"] = False

    out_meta = dict(meta or {})
    out_meta["quant"] = {
        "bits": bits,
        "group_size": group_size,
        "inference_only": inference_only,
        "quantized_params": q_params,
        "fp16_params": fp16_params,
    }
    return {
        "format": QUANT_FORMAT,
        "config": cfg_dict,
        "q_tensors": q_tensors,
        "fp16_tensors": fp16_tensors,
        "meta": out_meta,
    }


def save_quantized_checkpoint(
    model: ChessTransformer,
    path: str | Path,
    *,
    bits: int = 6,
    group_size: int = 64,
    inference_only: bool = True,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save a bit-packed quantized `ChessTransformer` checkpoint to `path`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = quantize_model_dict(
        model,
        bits=bits,
        group_size=group_size,
        inference_only=inference_only,
        meta=meta,
    )
    torch.save(payload, out)
    return out


def load_quantized_payload(
    payload: dict[str, Any],
    device: str | torch.device = "cpu",
) -> tuple[ChessTransformer, dict[str, Any]]:
    """Reconstruct a `ChessTransformer` from a `quant_v1` payload."""
    cfg = TransformerConfig(**payload["config"])
    model = ChessTransformer(cfg)
    sd: dict[str, torch.Tensor] = {}
    for name, entry in payload["q_tensors"].items():
        sd[name] = dequantize_tensor_packed(entry)
    for name, tensor in payload["fp16_tensors"].items():
        sd[name] = tensor.float() if tensor.is_floating_point() else tensor
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return model, dict(payload.get("meta", {}))


def accelerate_cpu_int8(model: ChessTransformer) -> ChessTransformer:
    """Convert `nn.Linear` layers of a CPU `ChessTransformer` to FBGEMM dynamic `INT8`."""
    model.eval().cpu()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", UserWarning)
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Pack a ChessTransformer .pt checkpoint into INT8 / INT6 / INT4."
    )
    ap.add_argument("src", type=Path, help="Source FP32/FP16 .pt checkpoint")
    ap.add_argument("--bits", type=int, choices=(4, 6, 8), default=6)
    ap.add_argument("--group-size", type=int, default=64, help="Group size (0 = per-tensor)")
    ap.add_argument(
        "--keep-train-heads",
        action="store_true",
        help="Keep training-only reply/WDL heads instead of stripping them",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output quantized .pt path")
    args = ap.parse_args(argv)

    model, meta = load_checkpoint(args.src, "cpu")
    out = args.out or args.src.with_name(f"{args.src.stem}-int{args.bits}.pt")
    save_quantized_checkpoint(
        model,
        out,
        bits=args.bits,
        group_size=args.group_size,
        inference_only=not args.keep_train_heads,
        meta=meta,
    )
    q_model, q_meta = load_checkpoint(out, "cpu")

    # Quick parity check on the starting position
    import chess

    from .moves import legal_moves_encoded, pack_board

    board = chess.Board()
    pb, pf = pack_board(board)
    b_t = torch.from_numpy(np.frombuffer(pb, dtype=np.uint8).copy())[None]
    f_t = torch.tensor([pf], dtype=torch.uint8)
    _, idx = legal_moves_encoded(board)
    with torch.inference_mode():
        p0, v0 = model(b_t, f_t)
        p1, v1 = q_model(b_t, f_t)
        val0 = float(model.expected_value(v0).item())
        val1 = float(q_model.expected_value(v1).item())
    lp0, lp1 = p0[0, idx], p1[0, idx]
    top1_agree = int(lp0.argmax().item()) == int(lp1.argmax().item())
    src_mb = args.src.stat().st_size / (1024 * 1024)
    dst_mb = out.stat().st_size / (1024 * 1024)
    n_inf = count_params(model, inference_only=True)
    print(
        f"packed {args.src.name} -> {out.name}: {src_mb:.2f} MB -> {dst_mb:.2f} MB "
        f"({src_mb / max(dst_mb, 1e-6):.1f}x, {dst_mb * 1024 * 1024 / max(n_inf, 1):.2f} B/param, "
        f"INT{args.bits}-g{args.group_size}) | "
        f"start-pos top1_agree={top1_agree} max|d_logit|={(lp0 - lp1).abs().max().item():.3f} "
        f"|dv|={abs(val0 - val1):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Searchless Lc0 attention net (BT4 and relatives) as an engine, run natively in PyTorch.

Plays the highest-policy legal move from one forward pass. With `top_k > 1` it reranks the
top-k policy moves by the net's own WDL value of each child, like `TransformerBot`.

The net sees the game's move history (up to 8 boards), with lc0's `fen_only` fill for the
part of the history before the starting FEN, as lc0 itself does. `history=0` encodes the
position alone, as when labelling Eval DB positions.

Weights are an `.npz` of the initializers of an `lc0 leela2onnx --onnx2pytorch` export
(see `nn/lc0_net.py`). One copy of each net is shared by every engine in the process.
"""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import torch

from .. import rules
from ..nn.lc0 import encode_planes, legal_policy_indices
from ..nn.lc0_net import Lc0AttentionNet, load_lc0_npz, masks_to_tensor
from .base import BaseEngine, Limits, pick_device

_NETS: dict[tuple[str, str], Lc0AttentionNet] = {}


def _net(path: Path, device: torch.device) -> Lc0AttentionNet:
    key = (str(path.resolve()), str(device))
    if key not in _NETS:
        _NETS[key] = load_lc0_npz(path).to(device).eval()
    return _NETS[key]


class Lc0Bot(BaseEngine):
    def __init__(
        self,
        weights: str | Path,
        *,
        device: str = "auto",
        top_k: int = 0,
        history: bool = True,
        name: str | None = None,
    ):
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        self.device = pick_device(device)
        self.model = _net(Path(weights), self.device)
        self.top_k = top_k
        self.history = history
        self.fp16 = self.device.type == "cuda"
        tags = [f"top_k={top_k}"] if top_k > 1 else []
        if not history:
            tags.append("no history")
        label = Path(weights).name.removesuffix(".weights.npz").removesuffix(".npz")
        self.name = name or f"Lc0 {label}" + (f" ({', '.join(tags)})" if tags else "")

    def _encode(self, board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
        if not self.history:
            board = chess.Board(board.fen())
        return encode_planes(board, fill="fen_only")

    @torch.inference_mode()
    def _forward(self, boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray]:
        enc = [self._encode(b) for b in boards]
        m = masks_to_tensor(np.stack([e[0] for e in enc])).to(self.device)
        v = torch.from_numpy(np.stack([e[1] for e in enc])).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            pol, wdl = self.model(m, v)
        return pol.float().cpu().numpy(), wdl.float().cpu().numpy()

    def evaluate(self, board: chess.Board) -> float:
        """Expected score in [0, 1] for the side to move, exact on terminal boards."""
        outcome = rules.outcome(board)
        if outcome is not None:
            return 0.5 if outcome.winner is None else float(outcome.winner == board.turn)
        _, wdl = self._forward([board])
        return float(wdl[0, 0] + 0.5 * wdl[0, 1])

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move:
        pol, _ = self._forward([board])
        moves, lc0_idx, _ = legal_policy_indices(board)
        logits = pol[0, lc0_idx]
        if self.top_k <= 1 or len(moves) == 1:
            return moves[int(np.argmax(logits))]

        k = min(self.top_k, len(moves))
        order = np.argsort(-logits, kind="stable")[:k]
        scores = np.empty(k)
        live: list[int] = []
        children: list[chess.Board] = []
        for slot, i in enumerate(order):
            child = board.copy()
            child.push(moves[int(i)])
            outcome = rules.outcome(child)
            if outcome is not None:
                scores[slot] = 0.5 if outcome.winner is None else 0.0
            else:
                live.append(slot)
                children.append(child)
        if children:
            _, wdl = self._forward(children)
            scores[live] = np.clip(wdl[:, 0] + 0.5 * wdl[:, 1], 1e-6, 1 - 1e-6)
        return moves[int(order[int(np.argmin(scores))])]

"""Teacher labelling of Eval DB shards (train/bt4_labels.py) and training on the labels."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from chess_platform.nn.lc0 import legal_policy_indices
from chess_platform.nn.moves import NO_MOVE, encode_move, pack_fen
from chess_platform.nn.transformer import ChessTransformer, TransformerConfig
from chess_platform.train import bt4_labels as bl
from chess_platform.train.eval_db import RECORD_DTYPE, build_shards
from chess_platform.train.train_transformer import (
    iter_shard_batches,
    teacher_policy_loss,
    train_model,
)

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq -",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6",
    "8/8/8/8/3pP3/8/8/k1K5 b - e3",
    "6k1/5ppp/8/8/8/8/8/RR4K1 w - -",
    "7k/8/8/8/8/8/8/K7 w - -",  # bare kings: 3 legal moves, fewer than TOP_K
]


def _record(fen: str) -> np.ndarray:
    packed, flags, _ = pack_fen(fen)
    rec = np.zeros(1, RECORD_DTYPE)
    rec["board"] = np.frombuffer(packed, np.uint8)
    rec["flags"] = flags
    return rec[0]


@pytest.mark.parametrize("fen", FENS)
def test_record_board_is_the_mover_pov_board(fen: str):
    board = chess.Board(fen)
    expected = board if board.turn == chess.WHITE else board.mirror()
    got = bl.record_board(_record(fen)["board"], int(_record(fen)["flags"]))
    assert got.turn == chess.WHITE
    assert got.board_fen() == expected.board_fen()
    assert got.castling_rights == expected.castling_rights
    assert got.ep_square == expected.ep_square
    # Our move indices are mover-POV, so they agree with the original board's.
    ours = sorted(encode_move(m, board.turn == chess.BLACK) for m in board.legal_moves)
    assert ours == sorted(int(i) for i in legal_policy_indices(got)[2])


class FakeTeacher(torch.nn.Module):
    """Policy logit = lc0 index (so the top moves are the highest indices); fixed WDL."""

    def forward(self, masks: torch.Tensor, values: torch.Tensor):
        n = masks.shape[0]
        pol = torch.arange(1858, dtype=torch.float32).repeat(n, 1) / 100
        wdl = torch.tensor([[0.5, 0.3, 0.2]]).repeat(n, 1)
        return pol, wdl


class SerialPool:
    def imap(self, fn, jobs):
        return map(fn, jobs)


def test_label_batch_top_k():
    recs = np.stack([_record(f) for f in FENS])
    enc = bl.encode_records(recs)
    out = bl.label_batch(FakeTeacher(), torch.device("cpu"), *enc)
    probs = out["probs"].astype(np.float32)
    assert np.all(np.diff(probs, axis=1) <= 1e-3)  # sorted, best first
    assert np.all(probs.sum(1) <= 1.0 + 1e-2)
    np.testing.assert_allclose(out["wdl"].astype(np.float32), [[0.5, 0.3, 0.2]] * len(FENS), 1e-3)
    for i, fen in enumerate(FENS):
        board = bl.record_board(recs[i]["board"], int(recs[i]["flags"]))
        moves, lc0_idx, our_idx = legal_policy_indices(board)
        k = min(bl.TOP_K, len(moves))
        best = our_idx[np.argsort(-lc0_idx)[:k]]
        assert list(out["moves"][i, :k]) == list(best), fen
        assert np.all(out["moves"][i, k:] == NO_MOVE)
    bare = FENS.index("7k/8/8/8/8/8/8/K7 w - -")
    assert probs[bare].sum() == pytest.approx(1.0, abs=1e-2)


def test_teacher_policy_loss_is_soft_ce():
    logits = torch.randn(2, 4168)
    t_moves = torch.tensor([[5, 9] + [NO_MOVE] * 6, [7, 1, 2] + [NO_MOVE] * 5])
    t_probs = torch.tensor([[0.3, 0.1] + [0.0] * 6, [0.5, 0.25, 0.25] + [0.0] * 5])
    logp = torch.log_softmax(logits, -1)
    expected = (
        -(
            (0.75 * logp[0, 5] + 0.25 * logp[0, 9])
            + (0.5 * logp[1, 7] + 0.25 * logp[1, 1] + 0.25 * logp[1, 2])
        )
        / 2
    )
    assert float(teacher_policy_loss(logits, t_moves, t_probs)) == pytest.approx(
        float(expected), rel=1e-5
    )


def test_label_shards_and_train(tmp_path: Path):
    jsonl = tmp_path / "train.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for i in range(24):
            for fen in FENS[:6]:
                line = next(iter(chess.Board(fen).legal_moves)).uci()
                pv = {"cp": 30 + i, "line": line}
                obj = {"fen": fen, "evals": [{"depth": 25 + i % 3, "pvs": [pv]}]}
                f.write(json.dumps(obj) + "\n")
    data = tmp_path / "shards"
    build_shards(
        jsonl, data, min_depth=20, num_shards=2, val_permille=250, workers=1, progress=False
    )
    labels = tmp_path / "labels"
    labels.mkdir()
    full = [p.name for p in sorted(data.glob("shard-*.bin")) if p.stat().st_size > 0]
    assert full
    for name in (full[0], "valid.bin"):  # any other shard stays unlabelled
        bl.label_file(
            data / name,
            labels / (name + ".npy"),
            FakeTeacher(),
            torch.device("cpu"),
            SerialPool(),
            chunk=16,
        )
    assert not list(labels.glob("*.tmp"))

    shards, ids, valid = bl.open_labelled(data, labels)
    assert ids == [int(full[0][6:11])] and len(valid) > 0
    assert valid.dtype == bl.JOINED_DTYPE
    rec = np.memmap(data / "valid.bin", dtype=RECORD_DTYPE, mode="r")
    assert np.array_equal(valid["board"], rec["board"])
    batch = next(iter_shard_batches(shards, 8, np.random.default_rng(0)))
    assert batch.dtype == bl.JOINED_DTYPE and len(batch) == 8

    model = ChessTransformer(TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=48))
    metrics = train_model(
        model,
        shards,
        valid,
        max_steps=4,
        bs=8,
        eval_every=2,
        puzzle_eval=0,
        compile_model=False,
        teacher_policy=1.0,
        teacher_value=0.5,
    )
    assert {"val_t_pol_loss", "val_t_top1", "val_t_mae"} <= metrics.keys()
    assert metrics["val_sel_loss"] == pytest.approx(metrics["val_t_pol_loss"])


def test_label_file_mid_shard_pause_and_resume(tmp_path: Path):
    recs = np.stack([_record(f) for f in (FENS[:6] * 5)])  # 30 records
    src = tmp_path / "shard-00000.bin"
    recs.tofile(src)
    dst_full = tmp_path / "full.npy"
    dst_res = tmp_path / "resumed.npy"

    n_full = bl.label_file(
        src, dst_full, FakeTeacher(), torch.device("cpu"), SerialPool(), chunk=8
    )
    assert n_full == len(recs)

    calls = 0

    def stop_after_two() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    paused_at = bl.label_file(
        src,
        dst_res,
        FakeTeacher(),
        torch.device("cpu"),
        SerialPool(),
        chunk=8,
        stop_check=stop_after_two,
    )
    assert paused_at == 16
    assert not dst_res.exists()
    assert dst_res.with_suffix(".npy.tmp").exists()
    assert dst_res.with_suffix(".npy.done").exists()

    n_done = bl.label_file(
        src, dst_res, FakeTeacher(), torch.device("cpu"), SerialPool(), chunk=8
    )
    assert n_done == len(recs)
    assert dst_res.exists()
    assert not dst_res.with_suffix(".npy.tmp").exists()
    assert not dst_res.with_suffix(".npy.done").exists()
    np.testing.assert_array_equal(np.load(dst_full), np.load(dst_res))


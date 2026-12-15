"""DAgger data pipeline (train/dagger.py): play, build, finalize, mix."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from chess_platform.engines import make_engine
from chess_platform.engines.base import Limits
from chess_platform.nn.moves import NO_MOVE, pack_fen
from chess_platform.nn.transformer import ChessTransformer, TransformerConfig, save_checkpoint
from chess_platform.train import dagger as dg
from chess_platform.train.bt4_labels import LABEL_DTYPE, open_labelled
from chess_platform.train.data import WP_K
from chess_platform.train.eval_db import RECORD_DTYPE

START = chess.Board().fen()


@pytest.fixture()
def student(tmp_path: Path) -> dg.TransformerPlayer:
    torch.manual_seed(0)
    ckpt = tmp_path / "tiny.pt"
    cfg = TransformerConfig(d_model=32, n_layers=1, n_heads=2, d_ff=48, d_pol=16)
    save_checkpoint(ChessTransformer(cfg).eval(), ckpt, name="tiny")
    return dg.TransformerPlayer(str(ckpt), torch.device("cpu"))


def _play(student, opponent, n=4, **kw):
    opts = dict(
        student_s=dg.Sampling(1.0, 4, 0.05),
        opp_s=dg.Sampling(1.0, 4, 0.05),
        limits=Limits(),
        max_plies=40,
        resign_moves=4,
        resign_value=0.0,  # never resign: the random net is never certain
        seed=0,
        concurrency=3,
    )
    opts.update(kw)
    return dg.play_games(student, opponent, [START] * n, **opts)


def test_self_play_records_every_ply_but_the_start(student):
    fens, results = _play(student, student)
    assert len(results) == 4
    assert all(chess.Board(f).is_valid() for f in fens)
    assert START not in fens
    assert len(fens) <= 4 * 40


def test_engine_opponent_records_only_student_moves(student):
    fens, results = _play(student, make_engine("random"), n=4)
    assert len(results) == 4 and all(0.0 <= r <= 1.0 for r in results)
    # Games alternate colours: the student is White in games 0 and 2, Black in 1 and 3.
    turns = {chess.Board(f).turn for f in fens}
    assert turns == {chess.WHITE, chess.BLACK}


def test_pick_is_greedy_after_the_opening():
    moves = list(chess.Board().legal_moves)
    logits = np.zeros(len(moves))
    logits[5] = 10.0
    rng = np.random.default_rng(0)
    s = dg.Sampling(temp=1.0, open_plies=2, eps=0.0)
    assert all(dg.pick(moves, logits, ply, s, rng) == moves[5] for ply in range(2, 20))


def test_build_finalize_mix(tmp_path: Path):
    puzzle = "6k1/5ppp/8/8/8/8/8/RR4K1 w - - 0 1"
    fens = [
        "8/8/3k4/8/8/4K3/2R5/8 w - - 0 1",
        "8/8/3k4/8/8/4K3/2R5/8 w - - 0 1",  # duplicate
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        chess.Board(puzzle).mirror().fen(),  # a puzzle position, colours flipped
    ]
    csv = tmp_path / "puzzles.csv"
    csv.write_text(f"PuzzleId,Rating,FEN,Moves,PGN\np1,900,{puzzle},a1a8,\n")
    play_dir = tmp_path / "play"
    play_dir.mkdir()
    (play_dir / "fens.txt").write_text("\n".join(fens) + "\n")
    data = tmp_path / "dg"
    dg.main(
        ["build", str(play_dir), "--out", str(data), "--shard-rows", "10", "--puzzles", str(csv)]
    )
    meta = json.loads((data / "meta.json").read_text())
    assert meta["train_positions"] == 2 and meta["num_shards"] == 1
    assert meta["excluded_puzzle"] == 1
    rec = np.fromfile(data / "shard-00000.bin", dtype=RECORD_DTYPE)
    want = {pack_fen(f)[0] for f in fens[:3]}
    assert {bytes(r["board"]) for r in rec} == want
    assert np.all(rec["moves"] == NO_MOVE)

    labels = tmp_path / "dg-labels"
    labels.mkdir()
    lab = np.zeros(2, LABEL_DTYPE)
    lab["moves"] = NO_MOVE
    lab["moves"][:, 0] = [100, 200]
    lab["wdl"] = [[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]]
    np.save(labels / "shard-00000.bin.npy", lab)
    dg.main(["finalize", "--data", str(data), "--labels", str(labels)])
    rec = np.fromfile(data / "shard-00000.bin", dtype=RECORD_DTYPE)
    assert list(rec["moves"][:, 0]) == [100, 200]
    wp = 1 / (1 + np.exp(-WP_K * rec["cps"][:, 0].astype(np.float64)))
    np.testing.assert_allclose(wp, [0.8, 0.15], atol=2e-3)

    # A base dataset with one labelled shard and a labelled validation file.
    base, base_lab = tmp_path / "base", tmp_path / "base-lab"
    base.mkdir()
    base_lab.mkdir()
    for name, n in (("shard-00000.bin", 3), ("valid.bin", 2)):
        np.zeros(n, RECORD_DTYPE).tofile(base / name)
        np.save(base_lab / (name + ".npy"), np.zeros(n, LABEL_DTYPE))
    out_d, out_l = tmp_path / "mix", tmp_path / "mix-lab"
    dg.main(
        [
            "mix",
            "--base-data",
            str(base),
            "--base-labels",
            str(base_lab),
            "--base-shards",
            "0",
            "--dagger-data",
            str(data),
            "--dagger-labels",
            str(labels),
            "--out-data",
            str(out_d),
            "--out-labels",
            str(out_l),
        ]
    )
    shards, ids, valid = open_labelled(out_d, out_l)
    assert ids == [0, 1] and [len(s) for s in shards] == [3, 2] and len(valid) == 2
    joined = np.array(shards[1])
    assert list(joined["t_moves"][:, 0]) == [100, 200]


class _Crashy:
    name = "crashy"

    def choose(self, board, limits):
        raise RuntimeError("engine process died")

    def new_game(self):
        pass

    def close(self):
        pass


def test_crashed_opponent_is_replaced_and_its_game_dropped(student):
    reopened = []

    def reopen():
        reopened.append(1)
        return make_engine("random")

    fens, results = _play(student, _Crashy(), n=4, concurrency=1, reopen=reopen)
    assert reopened == [1]
    assert len(results) == 3  # the game in progress when it crashed has no score
    with pytest.raises(RuntimeError):
        _play(student, _Crashy(), n=1)

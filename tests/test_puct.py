"""Tests for GPU-batched shallow PUCT search, q_top_k guard, and PUCT Expert Iteration."""

from __future__ import annotations

import copy

import chess
import numpy as np
import torch

from chess_platform.engines.base import Limits
from chess_platform.engines.puct import batched_puct_search
from chess_platform.engines.registry import make_engine
from chess_platform.engines.transformer_bot import blend_q_logits
from chess_platform.nn.transformer import ChessTransformer, TransformerConfig, save_checkpoint
from chess_platform.train.rl_selfplay import OpponentEntry, ppo_update, rollout_games
from chess_platform.train.train_transformer import build_optimizers


def _tiny_q_model(seed: int = 0) -> ChessTransformer:
    torch.manual_seed(seed)
    cfg = TransformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=48,
        d_pol=16,
        value_bin_mode="logit",
        use_q_head=True,
    )
    return ChessTransformer(cfg)


def test_blend_q_logits_top_k_blocks_ood_tail():
    pol = np.array([4.0, 3.8, 0.5, -2.0], dtype=np.float32)
    # Move 3 is a low-policy blunder with a huge unsupervised OOD Q logit (+50)
    q = np.array([0.0, 2.0, 0.0, 50.0], dtype=np.float32)

    unguarded = blend_q_logits(pol, q, q_blend=0.5, q_top_k=0)
    assert int(np.argmax(unguarded)) == 3  # unguarded picks the OOD blunder

    guarded = blend_q_logits(pol, q, q_blend=0.5, q_top_k=2)
    # Top-2 by raw policy are slots 0 and 1; Q correctly reorders 1 above 0, while 3 stays tail
    assert int(np.argmax(guarded)) == 1
    assert guarded[1] > guarded[0] > guarded[2] > guarded[3]


def test_puct_finds_mate_in_1_and_matches_batched_vs_single():
    device = torch.device("cpu")
    model = _tiny_q_model(1).to(device).eval()

    # Scholar's mate: Qh5xf7# is mate in 1
    mate_board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    # Quiet opening + middlegame
    b1 = chess.Board()
    b2 = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5")

    # With enough nodes to explore legal moves (<= 43 legal moves here; use 64 nodes)
    # Actually let's test a sparse 5-legal-move mate-in-1 so 16 nodes is guaranteed to find it!
    sparse_mate = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")  # Re8#
    res_mate = batched_puct_search([sparse_mate], model, device, nodes=32, c_puct=2.0)[0]
    assert res_mate.best_move == chess.Move.from_uci("e1e8")
    assert np.isclose(res_mate.target_probs[res_mate.best_slot], 1.0)

    # Exact parity between B=1 sequential and B=3 batched search (batch_leaves_per_tree=1)
    boards = [b1, b2, mate_board]
    batched = batched_puct_search(
        boards, model, device, nodes=12, c_puct=1.5, q_blend=0.25, q_top_k=5
    )
    for b, br in zip(boards, batched, strict=True):
        sr = batched_puct_search(
            [b], model, device, nodes=12, c_puct=1.5, q_blend=0.25, q_top_k=5
        )[0]
        assert np.array_equal(br.visits, sr.visits)
        assert np.allclose(br.q_values, sr.q_values, atol=1e-5)
        assert br.best_move == sr.best_move
        assert np.isclose(br.target_probs.sum(), 1.0, atol=1e-5)
        assert int(br.visits.sum()) == 11  # 12 nodes = 1 root + 11 simulations


def test_puct_virtual_loss_and_registry_engine(tmp_path):
    device = torch.device("cpu")
    model = _tiny_q_model(2).to(device).eval()
    ckpt = tmp_path / "tiny_q.pt"
    save_checkpoint(model, ckpt, name="tiny-q")

    b = chess.Board()
    res_vl = batched_puct_search(
        [b], model, device, nodes=16, c_puct=1.5, batch_leaves_per_tree=4
    )[0]
    assert res_vl.best_move in b.legal_moves
    assert 1 <= int(res_vl.visits.sum()) <= 15
    assert np.isclose(res_vl.target_probs.sum(), 1.0, atol=1e-5)

    eng = make_engine(
        f"transformer:path={ckpt},device=cpu,nodes=12,c_puct=1.4,q_blend=0.3,q_top_k=5"
    )
    mv = eng.choose(b, Limits(movetime=0.1))
    assert mv in b.legal_moves
    assert "nodes=12" in eng.name


def test_puct_exiter_rollout_and_update_end_to_end():
    device = torch.device("cpu")
    model = _tiny_q_model(3).to(device)
    ref = copy.deepcopy(model).eval()
    opts = build_optimizers(model, "adamw", lr=1e-3, wd=0.0, device=device)

    starts = [
        chess.Board(),
        chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1"),
    ]
    opponents = [OpponentEntry(name="self", weight=1.0, kind="self")]
    rng = np.random.default_rng(7)

    rb = rollout_games(
        model,
        ref,
        opponents,
        None,
        starts,
        device=device,
        temp=0.5,
        opp_temp=0.5,
        max_plies=6,
        gamma=0.995,
        lam=0.92,
        rng=rng,
        puct_nodes=8,
        puct_cpuct=1.5,
        puct_visit_temp=1.0,
        puct_dirichlet_eps=0.15,
        puct_q_blend=0.25,
        puct_q_top_k=5,
    )
    assert rb.target_probs is not None
    assert torch.allclose(rb.target_probs.sum(dim=-1), torch.ones(rb.board.shape[0]), atol=1e-5)
    assert (rb.target_probs[~rb.legal_mask] == 0.0).all()
    assert "ex_flip_rate" in rb.stats and "ex_dq" in rb.stats

    w_before = model.pol_q.weight.detach().clone()
    upd = ppo_update(
        model,
        ref,
        opts,
        rb,
        device=device,
        temp=0.5,
        ppo_epochs=1,
        minibatch_size=8,
        clip_eps=0.15,
        kl_coef=0.05,
        val_coef=0.25,
        ent_coef=0.0,
        grad_clip=1.0,
        ppo_coef=0.0,
        exiter_coef=1.0,
        rng=rng,
    )
    assert upd["pg_loss"] == 0.0
    assert upd["exiter_loss"] >= 0.0
    assert not torch.allclose(model.pol_q.weight, w_before)

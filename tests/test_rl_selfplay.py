"""Tests for outcome-based RL self-play (PPO + GAE + legal-move KL)."""

from __future__ import annotations

import copy

import chess
import numpy as np
import torch

from chess_platform.nn.moves import NO_MOVE, pack_board
from chess_platform.nn.transformer import ChessTransformer, TransformerConfig
from chess_platform.train.eval_db import RECORD_DTYPE
from chess_platform.train.rl_selfplay import (
    OpponentEntry,
    StartPool,
    batch_eval_model,
    build_mpo_target,
    compute_gae,
    compute_ref_log_probs,
    eval_greedy_vs_ref,
    legal_kl_divergence,
    legal_policy_stats,
    ppo_update,
    rollout_games,
)
from chess_platform.train.train_transformer import build_optimizers


def _tiny_model(seed: int = 0) -> ChessTransformer:
    torch.manual_seed(seed)
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=48, d_pol=16)
    return ChessTransformer(cfg)


def test_compute_gae_mc_and_symmetry():
    # Pure Monte Carlo (lam=1, gamma=1): ret_wp equals exact outcome everywhere
    vals = [0.5, 0.6, 0.8]
    adv_w, ret_w = compute_gae(vals, outcome_wp=1.0, terminated=True, gamma=1.0, lam=1.0)
    assert np.allclose(ret_w, [1.0, 1.0, 1.0], atol=1e-6)
    assert np.allclose(adv_w, [2.0 * (1.0 - v) for v in vals], atol=1e-6)

    # Exact symmetry under perspective flip (wp -> 1 - wp) even with gamma < 1
    vals_b = [1.0 - v for v in vals]
    adv_w2, ret_w2 = compute_gae(vals, outcome_wp=1.0, terminated=True, gamma=0.99, lam=0.9)
    adv_b2, ret_b2 = compute_gae(vals_b, outcome_wp=0.0, terminated=True, gamma=0.99, lam=0.9)
    assert np.allclose(adv_w2, -adv_b2, atol=1e-6)
    assert np.allclose(ret_w2, 1.0 - ret_b2, atol=1e-6)


def test_compute_gae_blunder_localization_and_truncation():
    # Equal for 3 turns, then blunder drops value 0.5 -> 0.1 and loses
    adv, _ = compute_gae([0.5, 0.5, 0.5, 0.1], outcome_wp=0.0, terminated=True, gamma=1.0, lam=0.5)
    # The blunder move (index 2, transitioning 0.5 -> 0.1) must have the most negative advantage
    assert adv[2] < adv[1] < adv[0] < 0.0
    assert adv[2] < adv[3]  # index 3 started already lost (0.1 -> 0.0)

    # Truncation uses bootstrap_wp rather than outcome_wp
    adv_t, ret_t = compute_gae(
        [0.5, 0.5], outcome_wp=0.5, terminated=False, bootstrap_wp=0.9, gamma=1.0, lam=1.0
    )
    assert np.allclose(ret_t, [0.9, 0.9], atol=1e-6)
    assert np.all(adv_t > 0.7)


def test_legal_policy_stats_and_kl_ignore_illegal_moves():
    torch.manual_seed(0)
    pol = torch.randn(4, 4168)
    ref = pol.clone()
    # Huge logits on illegal slots must not affect legal probabilities or KL
    legal_idx = torch.tensor([[1, 5, 9, 0], [2, 8, 0, 0], [3, 4, 7, 10], [0, 1, 0, 0]])
    legal_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, True],
            [True, True, False, False],
        ]
    )
    action_slot = torch.tensor([1, 0, 3, 1])

    # Perturb an illegal move (index 200) massively in pol
    pol[:, 200] += 1000.0
    lp_a, lp1_a, p1_a, ent_a = legal_policy_stats(pol, legal_idx, legal_mask, action_slot, temp=0.5)
    lp_b, lp1_b, p1_b, ent_b = legal_policy_stats(ref, legal_idx, legal_mask, action_slot, temp=0.5)
    assert torch.allclose(lp_a, lp_b, atol=1e-6)
    assert torch.allclose(ent_a, ent_b, atol=1e-6)
    assert torch.allclose(p1_a.sum(dim=-1), torch.ones(4), atol=1e-6)

    kl_zero = legal_kl_divergence(lp1_a, p1_a, lp1_b, legal_mask)
    assert torch.allclose(kl_zero, torch.zeros(4), atol=1e-6)

    # Shifting a legal move makes KL strictly positive
    pol[:, 1] += 1.5
    _, lp1_c, p1_c, _ = legal_policy_stats(pol, legal_idx, legal_mask, action_slot, temp=0.5)
    kl_pos = legal_kl_divergence(lp1_c, p1_c, lp1_b, legal_mask)
    assert (kl_pos[0] > 0.0) and (kl_pos[3] > 0.0)
    assert torch.isclose(kl_pos[1], torch.tensor(0.0), atol=1e-6)


def test_rollout_and_ppo_update_end_to_end():
    device = torch.device("cpu")
    model = _tiny_model(0).to(device)
    ref = copy.deepcopy(model).eval()
    ema = copy.deepcopy(model).eval()
    opts = build_optimizers(model, "adamw", lr=1e-3, wd=0.01, device=device)

    starts = [
        chess.Board(),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
    ]
    opponents = [
        OpponentEntry(name="self", weight=0.5, kind="self"),
        OpponentEntry(name="ref", weight=0.5, kind="ref"),
    ]
    rng = np.random.default_rng(42)
    rb = rollout_games(
        model,
        ref,
        opponents,
        None,
        starts,
        device=device,
        temp=0.5,
        opp_temp=0.3,
        max_plies=12,
        gamma=0.995,
        lam=0.92,
        rng=rng,
    )
    assert rb.stats["games"] == 4.0
    assert rb.board.shape[0] > 0
    assert torch.isfinite(rb.advantages).all()
    assert ((rb.value_targets >= 0.0) & (rb.value_targets <= 1.0)).all()

    # Verify exact old_logp agreement with legal_policy_stats before any update (ratio == 1.0)
    with torch.no_grad():
        pol, _ = model(rb.board, rb.flags)
        new_lp, lp1, p1, _ = legal_policy_stats(
            pol, rb.legal_idx, rb.legal_mask, rb.action_slot, temp=0.5
        )
        assert torch.allclose(new_lp, rb.old_logp, atol=1e-4)
        ref_lp = compute_ref_log_probs(ref, rb, device)
        kl0 = legal_kl_divergence(lp1, p1, ref_lp, rb.legal_mask)
        assert torch.allclose(kl0, torch.zeros_like(new_lp), atol=1e-5)

    w_before = model.pol_q.weight.detach().clone()
    upd = ppo_update(
        model,
        ref,
        opts,
        rb,
        device=device,
        temp=0.5,
        ppo_epochs=2,
        minibatch_size=16,
        clip_eps=0.15,
        kl_coef=0.05,
        val_coef=0.25,
        ent_coef=0.0,
        grad_clip=1.0,
        ema_model=ema,
        ema_decay=0.9,
        rng=rng,
    )
    assert upd["minibatches"] >= 1
    assert not torch.allclose(model.pol_q.weight, w_before)
    assert not torch.allclose(ema.pol_q.weight, w_before)

    # Fast greedy eval vs ref runs cleanly
    sc, wins, draws, losses = eval_greedy_vs_ref(ema, ref, starts, device, max_plies=10)
    assert wins + draws + losses == 4
    assert 0.0 <= sc <= 1.0


def test_separate_critic_isolates_actor_value_head():
    device = torch.device("cpu")
    model = _tiny_model(1).to(device)
    ref = copy.deepcopy(model).eval()
    critic = copy.deepcopy(model)
    opts = build_optimizers(model, "adamw", lr=1e-3, wd=0.0, device=device)
    copts = build_optimizers(critic, "adamw", lr=1e-3, wd=0.0, device=device)
    starts = [chess.Board()]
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
        max_plies=8,
        gamma=0.995,
        lam=0.92,
        rng=rng,
        critic_model=critic,
    )
    actor_val_before = model.val_head[0].weight.detach().clone()
    critic_val_before = critic.val_head[0].weight.detach().clone()
    ppo_update(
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
        val_coef=0.0,
        ent_coef=0.0,
        grad_clip=1.0,
        critic_model=critic,
        critic_optimizers=copts,
        rng=rng,
    )
    # Actor's value head is completely untouched; separate critic updated cleanly
    assert torch.equal(model.val_head[0].weight, actor_val_before)
    assert not torch.allclose(critic.val_head[0].weight, critic_val_before)


def test_build_mpo_target_identity_tail_and_blunder_shift():
    logits = np.array([2.0, 1.2, 0.5, -0.3, -1.5, -2.0], dtype=np.float32)
    z = logits.astype(np.float64) - float(logits.max())
    pi_old = (np.exp(z) / np.exp(z).sum()).astype(np.float32)
    cand_slots = np.array([0, 1, 2], dtype=np.int32)

    # 1. Equal Q + alpha=1.0 -> exact identity fixed point
    q_eq = build_mpo_target(logits, cand_slots, np.array([0.55, 0.55, 0.55]), tau=0.03, alpha=1.0)
    assert np.isclose(q_eq.sum(), 1.0, atol=1e-6)
    assert np.allclose(q_eq, pi_old, atol=1e-6)

    # 2. Cand 0 blunders (0.20), cand 2 wins (0.85) -> mass shifts to 2, tail untouched
    q_shift = build_mpo_target(
        logits, cand_slots, np.array([0.20, 0.50, 0.85]), tau=0.03, alpha=1.0
    )
    assert np.isclose(q_shift.sum(), 1.0, atol=1e-6)
    assert np.allclose(q_shift[3:], pi_old[3:], atol=1e-6)
    assert np.isclose(q_shift[:3].sum(), pi_old[:3].sum(), atol=1e-6)
    assert q_shift[2] > 0.90 * pi_old[:3].sum()
    assert q_shift[0] < 1e-4


def test_detached_val_head_gives_zero_backbone_grad():
    model = _tiny_model(2)
    b = torch.zeros((4, 32), dtype=torch.uint8)
    f = torch.zeros(4, dtype=torch.uint8)

    _, val_logits = model(b, f, detach_value_trunk=True)
    loss = val_logits.pow(2).mean()
    loss.backward()

    # Backbone and policy head must receive zero / None gradient
    assert model.blocks[0].qkv.weight.grad is None
    assert model.pol_q.weight.grad is None
    # Value head and value pool must receive non-zero finite gradients
    assert model.val_pool.weight.grad is not None
    assert model.val_head[0].weight.grad is not None
    assert torch.isfinite(model.val_head[0].weight.grad).all()
    assert model.val_head[0].weight.grad.abs().sum() > 0


def test_exiter_mpo_and_detached_val_head_end_to_end():
    device = torch.device("cpu")
    model = _tiny_model(3).to(device)
    ref = copy.deepcopy(model).eval()
    critic = copy.deepcopy(model)
    opts = build_optimizers(model, "adamw", lr=1e-3, wd=0.0, device=device)
    copts = build_optimizers(critic, "adamw", lr=1e-3, wd=0.0, device=device)

    # Include a mate-in-1 board (White Qh5xf7#) alongside opening to test terminal Q=1.0 path
    starts = [
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"),
        chess.Board(),
    ]
    opponents = [OpponentEntry(name="self", weight=1.0, kind="self")]
    rng = np.random.default_rng(11)

    rb = rollout_games(
        model,
        ref,
        opponents,
        None,
        starts,
        device=device,
        temp=0.5,
        opp_temp=0.5,
        max_plies=8,
        gamma=0.995,
        lam=0.92,
        rng=rng,
        critic_model=critic,
        exiter_k=4,
        exiter_val_model=ref,
        exiter_tau=0.03,
        exiter_alpha=1.0,
    )
    assert rb.target_probs is not None
    assert rb.target_probs.shape == rb.legal_idx.shape
    assert torch.allclose(rb.target_probs.sum(dim=-1), torch.ones(rb.board.shape[0]), atol=1e-5)
    # Zero probability mass on padded illegal slots
    assert (rb.target_probs[~rb.legal_mask] == 0.0).all()
    assert "ex_flip_rate" in rb.stats and "ex_dq" in rb.stats

    pol_before = model.pol_q.weight.detach().clone()
    vh_before = model.val_head[0].weight.detach().clone()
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
        val_coef=0.0,
        ent_coef=0.0,
        grad_clip=1.0,
        ppo_coef=0.0,
        exiter_coef=1.0,
        val_head_coef=1.0,
        val_head_ref_mix=0.7,
        critic_model=critic,
        critic_optimizers=copts,
        rng=rng,
    )
    assert upd["pg_loss"] == 0.0
    assert upd["exiter_loss"] >= 0.0
    assert upd["vh_loss"] > 0.0
    assert not torch.allclose(model.pol_q.weight, pol_before)
    assert not torch.allclose(model.val_head[0].weight, vh_before)


def _tiny_lp12m_model(seed: int = 0) -> ChessTransformer:
    torch.manual_seed(seed)
    cfg = TransformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=48,
        d_pol=16,
        n_loops=2,
        relax_norm_bias=True,
        relax_rank=0,
        relax_ffn_rank=4,
        residual_decay=True,
        val_queries=4,
        value_bin_mode="logit",
        use_wdl_head=True,
        use_q_head=True,
    )
    return ChessTransformer(cfg)


def test_detached_q_head_zero_backbone_grad_and_logit_val_consistency():
    device = torch.device("cpu")
    model = _tiny_lp12m_model(5).to(device)
    b = torch.zeros((4, 32), dtype=torch.uint8)
    f = torch.zeros(4, dtype=torch.uint8)

    # 1. detach_q_trunk=True must produce zero/None grad on trunk & policy head
    _, _, aux = model(b, f, return_aux=True, detach_q_trunk=True)
    aux["q"].pow(2).mean().backward()
    assert model.blocks[0].qkv.weight.grad is None
    assert model.pol_q.weight.grad is None
    assert model.q_q is not None and model.q_q.weight.grad is not None
    assert model.q_q.weight.grad.abs().sum() > 0

    # 2. Separate critic + detached val_head + detached q_head on logit-binned lp12m model
    model = _tiny_lp12m_model(6).to(device)
    ref = copy.deepcopy(model).eval()
    critic = copy.deepcopy(model)
    opts = build_optimizers(model, "adamw", lr=3e-3, wd=0.0, device=device)
    copts = build_optimizers(critic, "adamw", lr=3e-3, wd=0.0, device=device)
    starts = [chess.Board()]
    opponents = [OpponentEntry(name="self", weight=1.0, kind="self")]
    rng = np.random.default_rng(19)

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
        critic_model=critic,
    )
    # Extreme high win-prob target (0.95): linear bins map bin ~0.95 -> logit center ~0.996!
    rb.value_targets = torch.full_like(rb.value_targets, 0.95)
    q_before = model.q_q.weight.detach().clone()
    for _ in range(15):
        upd = ppo_update(
            model,
            ref,
            opts,
            rb,
            device=device,
            temp=0.5,
            ppo_epochs=2,
            minibatch_size=len(rb.flags),
            clip_eps=0.15,
            kl_coef=0.05,
            val_coef=0.0,
            ent_coef=0.0,
            grad_clip=1.0,
            ppo_coef=0.0,
            val_head_coef=1.0,
            val_head_ref_mix=0.0,
            q_head_coef=1.0,
            q_head_ref_mix=0.5,
            critic_model=critic,
            critic_optimizers=copts,
            rng=rng,
        )
    assert upd["qh_loss"] > 0.0
    assert not torch.allclose(model.q_q.weight, q_before)
    with torch.no_grad():
        _, v_logits = model(rb.board, rb.flags)
        _, cv_logits = critic(rb.board, rb.flags)
        v_pred = float(model.expected_value(v_logits).mean().item())
        cv_pred = float(critic.expected_value(cv_logits).mean().item())
    # Must converge close to 0.95 (logit mode), NOT overshoot to ~0.995 (buggy linear mode)
    assert abs(v_pred - 0.95) < 0.03, f"expected ~0.95, got {v_pred}"
    assert abs(cv_pred - 0.95) < 0.03, f"expected ~0.95, got {cv_pred}"

    # 3. batch_eval_model respects q_blend
    pol0, _, _, _, _ = batch_eval_model(model, starts, device, q_blend=0.0)
    polq, _, _, _, _ = batch_eval_model(model, starts, device, q_blend=0.5)
    assert not np.allclose(pol0, polq)


def test_start_pool_tactical_mix(tmp_path):
    # Create a tiny synthetic shard with 4 balanced positions and 4 sharp tactical MultiPV positions
    bal_fens = [
        chess.STARTING_FEN,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    ]
    tac_fens = [
        "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "r2qkb1r/ppp2ppp/2np1n2/4p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2QK2R w KQkq - 0 6",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
    ]
    recs = np.zeros(len(bal_fens) + len(tac_fens), dtype=RECORD_DTYPE)
    for i, fen in enumerate(bal_fens):
        bd, fl = pack_board(chess.Board(fen))
        recs[i]["board"] = bd
        recs[i]["flags"] = fl
        recs[i]["depth"] = 20
        recs[i]["moves"] = (0, 1, NO_MOVE)
        recs[i]["cps"] = (25, 10, 0)  # quiet: |cp0| <= 150, wp gap ~0.014
    for j, fen in enumerate(tac_fens):
        idx = len(bal_fens) + j
        bd, fl = pack_board(chess.Board(fen))
        recs[idx]["board"] = bd
        recs[idx]["flags"] = fl
        recs[idx]["depth"] = 20
        recs[idx]["moves"] = (0, 1, NO_MOVE)
        recs[idx]["cps"] = (350, -50, 0)  # sharp: |cp0|=350 <= 800, wp gap ~0.33 >= 0.25

    recs.tofile(tmp_path / "shard-00000.bin")

    pool = StartPool(
        tmp_path,
        max_cp=150,
        tactical_frac=0.5,
        tactical_min_gap=0.25,
        tactical_max_cp=800,
        seed=0,
    )
    assert pool.n_balanced == 4
    assert pool.n_tactical == 4
    sampled = pool.sample(20)
    assert len(sampled) == 20
    # Verify sampled boards contain positions from BOTH pools
    bal_keys = {chess.Board(f).board_fen() for f in bal_fens} | {
        chess.Board(f).mirror().board_fen() for f in bal_fens
    }
    tac_keys = {chess.Board(f).board_fen() for f in tac_fens} | {
        chess.Board(f).mirror().board_fen() for f in tac_fens
    }
    n_bal = sum(b.board_fen() in bal_keys for b in sampled)
    n_tac = sum(b.board_fen() in tac_keys for b in sampled)
    assert n_bal == 10 and n_tac == 10

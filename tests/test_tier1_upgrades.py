"""Unit tests for Tier-1 pre-12M upgrades: MuonPlus, CautiousAdamW, horizontal mirroring."""

from __future__ import annotations

import chess
import numpy as np
import torch

from chess_platform.nn.moves import (
    MIRROR_MOVE_LUT,
    N_MOVES,
    NO_MOVE,
    decode_move,
    encode_move,
    encode_reply_uci,
    legal_moves_encoded,
    mirror_flags,
    mirror_move_indices,
    mirror_packed_boards,
    pack_board,
    unpack_board,
)
from chess_platform.nn.transformer import ChessTransformer, TransformerConfig
from chess_platform.train.bt4_labels import LABEL_DTYPE, record_board
from chess_platform.train.eval_db import RECORD_DTYPE
from chess_platform.train.muon_plus import (
    CautiousAdamW,
    MuonPlus,
    adjust_muon_lr,
    orthogonalize_2d,
)
from chess_platform.train.train_transformer import (
    apply_hflip_tensors,
    build_optimizers,
    parse_shard_spec,
    train_model,
)


def _mirror_chess_board_h(board: chess.Board) -> chess.Board:
    """Reference horizontal mirror (`sq ^ 7`) via python-chess for castling-free boards."""
    assert board.castling_rights == 0
    m = chess.Board(None)
    for sq, piece in board.piece_map().items():
        m.set_piece_at(sq ^ 7, piece)
    m.turn = board.turn
    m.castling_rights = 0
    m.ep_square = (board.ep_square ^ 7) if board.ep_square is not None else None
    return m


def _mirror_chess_move_h(mv: chess.Move) -> chess.Move:
    return chess.Move(mv.from_square ^ 7, mv.to_square ^ 7, promotion=mv.promotion)


def test_muon_plus_exact_parity_with_torch_muon() -> None:
    torch.manual_seed(0)
    w_ref = torch.nn.Parameter(torch.randn(64, 48))
    w_new = torch.nn.Parameter(w_ref.detach().clone())

    opt_ref = torch.optim.Muon(
        [w_ref], lr=2e-3, weight_decay=0.05, momentum=0.95, nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )
    opt_new = MuonPlus(
        [w_new],
        lr=2e-3,
        weight_decay=0.05,
        momentum=0.95,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
        split_chunks=1,
        polar_express=False,
        cautious_wd=False,
    )

    for _ in range(5):
        g = torch.randn_like(w_ref)
        w_ref.grad = g.clone()
        w_new.grad = g.clone()
        opt_ref.step()
        opt_new.step()

    assert torch.allclose(w_ref, w_new, atol=1e-6, rtol=1e-6)


def test_muon_plus_split_chunks_matches_separate_tensors() -> None:
    torch.manual_seed(1)
    # Fused [3*32, 32] QKV with split_chunks=3 must exactly match 3 independent [32, 32] weights
    w_fused = torch.nn.Parameter(torch.randn(96, 32))
    parts = [torch.nn.Parameter(w_fused[i * 32 : (i + 1) * 32].detach().clone()) for i in range(3)]

    opt_fused = MuonPlus(
        [{"params": [w_fused], "split_chunks": 3}],
        lr=1.5e-3,
        weight_decay=0.05,
        polar_express=True,
        cautious_wd=True,
    )
    opt_sep = MuonPlus(
        [{"params": parts, "split_chunks": 1}],
        lr=1.5e-3,
        weight_decay=0.05,
        polar_express=True,
        cautious_wd=True,
    )

    for _ in range(4):
        g = torch.randn_like(w_fused)
        w_fused.grad = g.clone()
        for i in range(3):
            parts[i].grad = g[i * 32 : (i + 1) * 32].clone()
        opt_fused.step()
        opt_sep.step()

    expected = torch.cat(parts, dim=0)
    assert torch.equal(w_fused, expected)


def test_polar_express_quality_and_update_rms() -> None:
    torch.manual_seed(2)
    u, _, vh = torch.linalg.svd(torch.randn(128, 128))
    g = u @ torch.diag(torch.logspace(-2.5, 0.0, 128)) @ vh
    target = u @ vh

    o_pe = orthogonalize_2d(g, polar_express=True).float()
    o_ns = orthogonalize_2d(g, polar_express=False).float()
    err_pe = (o_pe - target).norm() / target.norm()
    err_ns = (o_ns - target).norm() / target.norm()
    assert err_pe < err_ns * 0.65

    # Verify update RMS ~= 0.20 across rectangular shapes (QKV slice, gate/up slice, down)
    for shape in ((128, 128), (192, 128), (128, 192)):
        m = torch.randn(shape)
        o = orthogonalize_2d(m, polar_express=True).float()
        scale = adjust_muon_lr(1.0, "match_rms_adamw", shape)
        rms = float((o * scale).square().mean().sqrt())
        assert 0.16 <= rms <= 0.24, f"unexpected RMS {rms} for shape {shape}"


def test_cautious_weight_decay_alignment_mask() -> None:
    # Construct a controlled 1-step check for CautiousAdamW:
    # param[0] > 0 with grad[0] > 0 -> aligned (decays)
    # param[1] > 0 with grad[1] < 0 -> opposed (NO weight decay!)
    p = torch.nn.Parameter(torch.tensor([10.0, 10.0]))
    opt = CautiousAdamW([p], lr=0.1, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.5)
    p.grad = torch.tensor([1.0, -1.0])
    opt.step()
    # Both take step magnitude ~0.1 from Adam update, plus coord 0 gets -0.1*0.5*10 = -0.5 decay
    assert p[0].item() < 9.45
    assert abs(p[1].item() - 10.1) < 1e-4


def test_horizontal_mirror_lut_and_exact_chess_symmetry() -> None:
    # Involution check over all 4,168 moves + NO_MOVE preservation
    all_idx = np.arange(N_MOVES, dtype=np.int64)
    assert np.array_equal(MIRROR_MOVE_LUT[MIRROR_MOVE_LUT], all_idx)
    with_no = np.array([0, 4095, 4096, 4167, NO_MOVE], dtype=np.uint16)
    assert mirror_move_indices(with_no)[-1] == NO_MOVE
    assert np.array_equal(mirror_move_indices(mirror_move_indices(with_no)), with_no)

    # Exact symmetry against python-chess on tricky castling-free positions:
    # 1) White to move with legal en-passant capture (d5xe6)
    # 2) Black to move with legal en-passant capture (e4xd3)
    # 3) Promotion & underpromotion on a7/b8 and h7/g8
    test_fens = [
        "r3k2r/ppp2ppp/8/3Pp3/8/8/PPP2PPP/R3K2R w - e6 0 1",
        "4k3/ppp2ppp/8/8/3Pp3/8/PPP2PPP/4K3 b - d3 0 1",
        "1n2k3/P6P/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/p6p/1N2K3 b - - 0 1",
    ]
    for fen in test_fens:
        b = chess.Board(fen)
        bm = _mirror_chess_board_h(b)
        b_u8, fl = pack_board(b)
        bm_u8, flm = pack_board(bm)

        got_u8 = mirror_packed_boards(b_u8[None])[0]
        got_fl = int(mirror_flags(np.array([fl], dtype=np.uint8))[0])
        assert np.array_equal(unpack_board(got_u8), unpack_board(bm_u8))
        assert got_fl == flm
        assert record_board(got_u8, got_fl).epd() == record_board(bm_u8, flm).epd()

        # Every legal move (including underpromotions & EP) maps to its exact mirrored legal move
        moves, idx = legal_moves_encoded(b)
        m_idx = mirror_move_indices(idx)
        black = b.turn == chess.BLACK
        for mv, mi in zip(moves, m_idx, strict=True):
            expected_mv = _mirror_chess_move_h(mv)
            assert int(mi) == encode_move(expected_mv, black)
            assert decode_move(int(mi), bm) == expected_mv

        # Opponent reply encoding mirrors identically
        for mv in list(b.legal_moves)[:3]:
            b2 = b.copy()
            b2.push(mv)
            for rep in list(b2.legal_moves)[:3]:
                r_idx = encode_reply_uci(rep.uci(), root_black_to_move=black)
                rm_idx = encode_reply_uci(
                    _mirror_chess_move_h(rep).uci(), root_black_to_move=black
                )
                assert int(MIRROR_MOVE_LUT[r_idx]) == rm_idx


def test_apply_hflip_tensors_skips_castling_and_flips_teacher() -> None:
    b_castle = chess.Board()  # has KQkq -> MUST NOT flip
    b_free = chess.Board("4k3/ppp2ppp/8/3Pp3/8/8/PPP2PPP/4K3 w - e6 0 1")
    u0, f0 = pack_board(b_castle)
    u1, f1 = pack_board(b_free)

    board = torch.from_numpy(np.stack([u0, u1]))
    flags = torch.tensor([f0, f1], dtype=torch.uint8)
    m0 = encode_move(chess.Move.from_uci("e2e4"), False)
    m1 = encode_move(chess.Move.from_uci("d5e6"), False)
    moves = torch.tensor([[m0, NO_MOVE, NO_MOVE], [m1, NO_MOVE, NO_MOVE]], dtype=torch.int64)
    reply = torch.tensor([NO_MOVE, encode_reply_uci("f7e6", False)], dtype=torch.int64)
    t_moves = torch.tensor([[m0, NO_MOVE], [m1, NO_MOVE]], dtype=torch.int64)
    t_probs = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    t_wdl = torch.tensor([[0.5, 0.4, 0.1], [0.6, 0.3, 0.1]], dtype=torch.float32)

    rng = np.random.default_rng(0)
    lut_t = torch.from_numpy(MIRROR_MOVE_LUT)
    nb, nf, nm, nr, nt = apply_hflip_tensors(
        board, flags, moves, reply, (t_moves, t_probs, t_wdl), lut_t, 1.0, rng
    )
    assert nt is not None
    # Row 0 (castling rights present) untouched
    assert torch.equal(nb[0], board[0])
    assert nf[0] == flags[0]
    assert torch.equal(nm[0], moves[0])
    assert torch.equal(nt[0][0], t_moves[0])
    # Row 1 (castling-free) mirrored cleanly, including EP, move, reply, and teacher move
    assert not torch.equal(nb[1], board[1])
    assert int(nf[1]) == ((7 - 4) << 4)  # e-file (4) -> d-file (3)
    assert int(nm[1, 0]) == encode_move(chess.Move.from_uci("e5d6"), False)
    assert int(nm[1, 1]) == NO_MOVE
    assert int(nr[1]) == encode_reply_uci("c7d6", False)
    assert int(nt[0][1, 0]) == int(nm[1, 0])


def test_parse_shard_spec_and_end_to_end_cpu_train_smoke(tmp_path) -> None:
    assert parse_shard_spec("0-9") == list(range(10))
    assert parse_shard_spec("0-2,5,8-9") == [0, 1, 2, 5, 8, 9]

    cfg = TransformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=48,
        d_pol=16,
        schedule=(0, 1, 0, 1),
        relax_norm_bias=True,
        relax_ffn_rank=2,
        residual_decay=True,
        val_queries=4,
        value_bin_mode="logit",
        use_wdl_head=True,
        use_q_head=True,
    )
    model = ChessTransformer(cfg)
    opts = build_optimizers(
        model, "muon", 1e-3, 0.05, torch.device("cpu"),
        muon_split=True, muon_polar=True, cautious_wd=True,
    )
    assert isinstance(opts[0], MuonPlus)
    assert isinstance(opts[1], CautiousAdamW)
    chunks = sorted(g["split_chunks"] for g in opts[0].param_groups)
    assert chunks == [1, 2, 3]

    # Tiny labelled synthetic shard to verify full train_model + hflip + MuonPlus + resume
    b = chess.Board("4k3/ppp2ppp/8/3Pp3/8/8/PPP2PPP/4K3 w - e6 0 1")
    u8, fl = pack_board(b)
    m0 = encode_move(chess.Move.from_uci("d5e6"), False)
    n = 32
    joined_dtype = np.dtype(
        list(RECORD_DTYPE.descr)
        + [("t_moves", "<u2", 8), ("t_probs", "<f2", 8), ("t_wdl", "<f2", 3)]
    )
    arr = np.zeros(n, dtype=joined_dtype)
    arr["board"] = u8
    arr["flags"] = fl
    arr["depth"] = 20
    arr["moves"][:, 0] = m0
    arr["moves"][:, 1:] = NO_MOVE
    arr["cps"][:, 0] = 80
    arr["reply"] = NO_MOVE
    arr["t_moves"][:, 0] = m0
    arr["t_moves"][:, 1:] = NO_MOVE
    arr["t_probs"][:, 0] = 1.0
    arr["t_wdl"] = [0.6, 0.3, 0.1]
    assert LABEL_DTYPE.itemsize == 38

    metrics = train_model(
        model,
        [arr],
        arr[:8],
        max_steps=4,
        bs=8,
        accum=2,
        lr=2e-3,
        opt_name="muon",
        muon_split=True,
        muon_polar=True,
        cautious_wd=True,
        hflip_prob=0.5,
        hflip_off_frac=0.25,
        wdl_weight=0.25,
        q_weight=0.5,
        teacher_policy=1.0,
        teacher_value=0.5,
        teacher_disagree_sf=0.5,
        eval_every=2,
        puzzle_eval=0,
        compile_model=False,
        prefetch=False,
        resume_path=tmp_path / "smoke-resume.pt",
        checkpoint_path=tmp_path / "smoke.pt",
    )
    assert np.isfinite(metrics["val_pol_loss"])
    assert (tmp_path / "smoke.pt").exists()
    assert not (tmp_path / "smoke-resume.pt").exists()


def _make_synthetic_shard(n: int = 32) -> np.ndarray:
    b = chess.Board("4k3/ppp2ppp/8/3Pp3/8/8/PPP2PPP/4K3 w - e6 0 1")
    u8, fl = pack_board(b)
    m0 = encode_move(chess.Move.from_uci("d5e6"), False)
    joined_dtype = np.dtype(
        list(RECORD_DTYPE.descr)
        + [("t_moves", "<u2", 8), ("t_probs", "<f2", 8), ("t_wdl", "<f2", 3)]
    )
    arr = np.zeros(n, dtype=joined_dtype)
    arr["board"] = u8
    arr["flags"] = fl
    arr["depth"] = 20
    arr["moves"][:, 0] = m0
    arr["moves"][:, 1:] = NO_MOVE
    arr["cps"][:, 0] = 80
    arr["reply"] = NO_MOVE
    arr["t_moves"][:, 0] = m0
    arr["t_moves"][:, 1:] = NO_MOVE
    arr["t_probs"][:, 0] = 1.0
    arr["t_wdl"] = [0.6, 0.3, 0.1]
    return arr


def _tiny_cfg() -> TransformerConfig:
    return TransformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=48,
        d_pol=16,
        schedule=(0, 1, 0, 1),
        relax_norm_bias=True,
        relax_ffn_rank=2,
        residual_decay=True,
        val_queries=4,
        value_bin_mode="logit",
        use_wdl_head=True,
        use_q_head=True,
    )


def test_wsd_save_state_and_branch_exact_continuation(tmp_path) -> None:
    """Splitting a 4-step WSD stable run into 2 + 2 via --save-state / --branch-from must match."""
    cfg = _tiny_cfg()
    arr = _make_synthetic_shard(32)
    common = {
        "bs": 8,
        "accum": 2,
        "lr": 2e-3,
        "opt_name": "muon",
        "muon_split": True,
        "muon_polar": True,
        "cautious_wd": True,
        "lr_schedule": "wsd",
        "decay_frac": 0.0,
        "warmup_frac": 0.0,
        "ema_decay": 0.9995,
        "hflip_prob": 0.5,
        "hflip_off_frac": 0.0,
        "wdl_weight": 0.25,
        "q_weight": 0.5,
        "teacher_policy": 1.0,
        "teacher_value": 0.5,
        "teacher_disagree_sf": 0.5,
        "eval_every": 0,
        "puzzle_eval": 0,
        "compile_model": False,
        "prefetch": False,
        "seed": 7,
    }

    # Continuous 4-step reference
    torch.manual_seed(123)
    m_ref = ChessTransformer(cfg)
    init_sd = {k: v.clone() for k, v in m_ref.state_dict().items()}
    ref_state_path = tmp_path / "ref-state.pt"
    train_model(
        m_ref,
        [arr],
        arr[:8],
        max_steps=4,
        save_state_path=ref_state_path,
        checkpoint_path=tmp_path / "ref.pt",
        **common,
    )

    # Split 2 + 2 via save_state_path -> branch_from_path
    m_p1 = ChessTransformer(cfg)
    m_p1.load_state_dict(init_sd)
    p1_state_path = tmp_path / "p1-state.pt"
    train_model(
        m_p1,
        [arr],
        arr[:8],
        max_steps=2,
        save_state_path=p1_state_path,
        checkpoint_path=tmp_path / "p1.pt",
        **common,
    )
    assert p1_state_path.exists()

    m_p2 = ChessTransformer(cfg)
    p2_state_path = tmp_path / "p2-state.pt"
    train_model(
        m_p2,
        [arr],
        arr[:8],
        max_steps=2,
        branch_from_path=p1_state_path,
        save_state_path=p2_state_path,
        checkpoint_path=tmp_path / "p2.pt",
        **common,
    )

    s_ref = torch.load(ref_state_path, map_location="cpu", weights_only=False)
    s_p2 = torch.load(p2_state_path, map_location="cpu", weights_only=False)
    assert s_p2["step"] == 2
    assert s_p2["ema_step_offset"] == 2

    for k in s_ref["model"]:
        assert torch.allclose(s_ref["model"][k], s_p2["model"][k], atol=1e-6, rtol=1e-6), (
            f"raw weight mismatch on {k}"
        )
    for k in s_ref["ema"]:
        assert torch.allclose(s_ref["ema"][k], s_p2["ema"][k], atol=1e-6, rtol=1e-6), (
            f"EMA mismatch on {k}"
        )
    # Optimizer buffers (MuonPlus momentum + CautiousAdamW step/moments) match identically
    for o_ref, o_p2 in zip(s_ref["opts"], s_p2["opts"], strict=True):
        assert set(o_ref["state"].keys()) == set(o_p2["state"].keys())
        for pid in o_ref["state"]:
            for sk, sv in o_ref["state"][pid].items():
                got = o_p2["state"][pid][sk]
                if isinstance(sv, torch.Tensor):
                    assert torch.allclose(sv, got, atol=1e-6, rtol=1e-6)
                else:
                    assert sv == got


def test_branch_from_cooldown_resume_precedence_and_mismatch(tmp_path) -> None:
    """Verify decay cooldown branching, optimizer-mismatch guard, and --resume precedence."""
    import pytest

    cfg = _tiny_cfg()
    arr = _make_synthetic_shard(32)
    base_state = tmp_path / "stable-state.pt"
    train_model(
        ChessTransformer(cfg),
        [arr],
        arr[:8],
        max_steps=2,
        bs=8,
        lr=2e-3,
        opt_name="muon",
        muon_split=True,
        muon_polar=True,
        cautious_wd=True,
        lr_schedule="wsd",
        decay_frac=0.0,
        warmup_frac=0.0,
        ema_decay=0.9995,
        eval_every=0,
        puzzle_eval=0,
        compile_model=False,
        prefetch=False,
        save_state_path=base_state,
        checkpoint_path=tmp_path / "stable.pt",
    )

    # Optimizer-mode mismatch must raise a clear ValueError
    with pytest.raises(ValueError, match="muon_split"):
        train_model(
            ChessTransformer(cfg),
            [arr],
            arr[:8],
            max_steps=2,
            bs=8,
            lr=2e-3,
            opt_name="muon",
            muon_split=False,
            muon_polar=True,
            cautious_wd=True,
            lr_schedule="decay",
            ema_decay=0.9995,
            eval_every=0,
            puzzle_eval=0,
            compile_model=False,
            prefetch=False,
            branch_from_path=base_state,
        )

    # Cooldown branch saves its own state with accumulated ema_step_offset
    cd_state = tmp_path / "cd-state.pt"
    cd_resume = tmp_path / "cd-resume.pt"
    train_model(
        ChessTransformer(cfg),
        [arr],
        arr[:8],
        max_steps=2,
        bs=8,
        lr=2e-3,
        opt_name="muon",
        muon_split=True,
        muon_polar=True,
        cautious_wd=True,
        lr_schedule="decay",
        ema_decay=0.9995,
        eval_every=1,
        puzzle_eval=0,
        compile_model=False,
        prefetch=False,
        branch_from_path=base_state,
        save_state_path=cd_state,
        resume_path=cd_resume,
        checkpoint_path=tmp_path / "cd.pt",
    )
    assert (tmp_path / "cd.pt").exists()
    assert (tmp_path / "cd-last.pt").exists()
    assert cd_state.exists()
    assert not cd_resume.exists()
    loaded_cd = torch.load(cd_state, map_location="cpu", weights_only=False)
    assert loaded_cd["ema_step_offset"] == 2
    assert loaded_cd["step"] == 2

    # If a paused cooldown has BOTH resume_path and branch_from_path, resume_path wins
    paused = torch.load(cd_state, map_location="cpu", weights_only=False)
    paused["step"] = 1
    paused["total_steps"] = 2
    paused_resume = tmp_path / "paused-resume.pt"
    torch.save(paused, paused_resume)
    resumed_state = tmp_path / "resumed-state.pt"
    train_model(
        ChessTransformer(cfg),
        [arr],
        arr[:8],
        max_steps=2,
        bs=8,
        lr=2e-3,
        opt_name="muon",
        muon_split=True,
        muon_polar=True,
        cautious_wd=True,
        lr_schedule="decay",
        ema_decay=0.9995,
        eval_every=0,
        puzzle_eval=0,
        compile_model=False,
        prefetch=False,
        branch_from_path=base_state,
        resume_path=paused_resume,
        save_state_path=resumed_state,
        checkpoint_path=tmp_path / "resumed.pt",
    )
    loaded_res = torch.load(resumed_state, map_location="cpu", weights_only=False)
    # Resumed at step=1 -> only ran 1 step (step=2) while preserving ema_step_offset=2
    assert loaded_res["step"] == 2
    assert loaded_res["ema_step_offset"] == 2
    assert not paused_resume.exists()

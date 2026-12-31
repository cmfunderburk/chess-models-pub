import copy
import json
import subprocess
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from chess_platform.engines import Engine, Limits, make_engine
from chess_platform.engines.transformer_bot import TransformerBot, _repeating_moves
from chess_platform.eval.puzzles import Puzzle, evaluate_puzzles
from chess_platform.nn.moves import (
    N_MOVES,
    NO_EP,
    NO_MOVE,
    decode_move,
    encode_move,
    encode_move_uci,
    encode_reply_uci,
    pack_board,
    pack_fen,
    unpack_board,
)
from chess_platform.nn.quant import save_quantized_checkpoint
from chess_platform.nn.transformer import (
    ChessTransformer,
    TransformerConfig,
    count_params,
    hl_gauss_target,
    load_checkpoint,
    save_checkpoint,
)
from chess_platform.train.eval_db import MATE_CP, build_shards, open_shards, parse_eval_line
from chess_platform.train.train_transformer import PRESETS, train_model


def test_pack_fen_matches_pack_board_and_roundtrips():
    fens = [
        chess.STARTING_FEN,
        # Black to move with en passant capture legal (e3) and asymmetric castling
        "r3k2r/ppp2ppp/2n5/3p4/3pP3/5N2/PPP2PPP/R3K2R b Kq e3 0 10",
        # White to move with legal en passant (d6)
        "rnbqkbnr/ppp2ppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        # Promotion position for Black
        "4k3/8/8/8/8/8/p1p5/1N2K3 b - - 0 40",
        # Promotion position for White
        "1n2k3/P1P5/8/8/8/8/8/4K3 w - - 0 40",
    ]
    for fen in fens:
        board = chess.Board(fen)
        packed_b, flags_b = pack_board(board)
        packed_f, flags_f, black = pack_fen(board.epd())
        assert black == (board.turn == chess.BLACK)
        assert bytes(packed_b.tobytes()) == packed_f
        assert flags_b == flags_f
        unpacked = unpack_board(packed_b)
        assert unpacked.shape == (64,)
        assert unpacked.max() <= 12

        # Every legal move round-trips through encode_move <-> decode_move and matches UCI
        seen = set()
        for move in board.legal_moves:
            idx = encode_move(move, black)
            idx_uci = encode_move_uci(move.uci(), black)
            assert idx == idx_uci
            assert 0 <= idx < N_MOVES
            assert idx not in seen
            seen.add(idx)
            assert decode_move(idx, board) == move


def test_flags_bit_layout():
    # White to move, Kq castling, legal ep on d6 (file 3)
    board = chess.Board("rnbqkbnr/ppp2ppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w Kq d6 0 3")
    _, flags = pack_board(board)
    assert (flags & 0x0F) == (1 | 8)  # us_K (1) + them_Q (8)
    assert (flags >> 4) == 3  # d-file

    # No castling, no legal ep
    board2 = chess.Board("4k3/8/8/8/8/8/8/4K3 b - - 0 1")
    _, flags2 = pack_board(board2)
    assert (flags2 & 0x0F) == 0
    assert (flags2 >> 4) == NO_EP


def test_parse_eval_line_signs_multipv_and_filters():
    # Black to move; Stockfish reports White-POV cp=-250 (good for Black => mover cp=+250)
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"
    line = json.dumps(
        {
            "fen": fen,
            "evals": [
                {"depth": 18, "knodes": 100, "pvs": [{"cp": -100, "line": "e7e5"}]},
                {
                    "depth": 30,
                    "knodes": 5000,
                    "pvs": [
                        {"cp": -250, "line": "c7c5 g1f3 d7d6"},
                        {"cp": -200, "line": "e7e5 g1f3"},
                    ],
                },
            ],
        }
    )
    status, _bucket, rec_bytes = parse_eval_line(line, min_depth=20, num_shards=8)
    assert status == "ok" and rec_bytes is not None
    rec = np.frombuffer(
        rec_bytes,
        dtype=np.dtype(
            [
                ("board", "u1", 32),
                ("flags", "u1"),
                ("depth", "u1"),
                ("moves", "<u2", 3),
                ("cps", "<i2", 3),
                ("reply", "<u2"),
            ]
        ),
    )[0]
    assert rec["depth"] == 30
    assert rec["moves"][0] == encode_move_uci("c7c5", True)
    assert rec["moves"][1] == encode_move_uci("e7e5", True)
    assert rec["moves"][2] == NO_MOVE
    assert rec["cps"][0] == 250
    assert rec["cps"][1] == 200
    assert rec["reply"] == encode_reply_uci("g1f3", True)

    # Mate sign flip: Black to move, White-POV mate=-3 (Black mates in 3 => mover +(MATE_CP - 3))
    mate_line = json.dumps(
        {"fen": fen, "evals": [{"depth": 25, "pvs": [{"mate": -3, "line": "c7c5"}]}]}
    )
    _, _, rec_m = parse_eval_line(mate_line, min_depth=20)
    assert rec_m is not None
    cp0 = int(np.frombuffer(rec_m, dtype="<i2", count=1, offset=40)[0])
    assert cp0 == MATE_CP - 3

    # Depth filter and puzzle exclusion
    assert parse_eval_line(line, min_depth=35)[0] == "depth"
    assert parse_eval_line(line, min_depth=20, excluded_fens={fen})[0] == "puzzle"

    # Lichess Chess960-style castling notation (e1h1/e1a1/e8h8/e8a8) normalized to standard UCI
    castle_fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -"
    castle_line = json.dumps(
        {
            "fen": castle_fen,
            "evals": [
                {
                    "depth": 25,
                    "pvs": [
                        {"cp": 10, "line": "e1h1 e8a8"},
                        {"cp": 5, "line": "e1a1 e8h8"},
                    ],
                }
            ],
        }
    )
    _, _, rec_c = parse_eval_line(castle_line, min_depth=20)
    assert rec_c is not None
    c_arr = np.frombuffer(
        rec_c,
        dtype=np.dtype(
            [
                ("board", "u1", 32),
                ("flags", "u1"),
                ("depth", "u1"),
                ("moves", "<u2", 3),
                ("cps", "<i2", 3),
                ("reply", "<u2"),
            ]
        ),
    )[0]
    assert c_arr["moves"][0] == encode_move_uci("e1g1", False)
    assert c_arr["moves"][1] == encode_move_uci("e1c1", False)
    assert c_arr["reply"] == encode_reply_uci("e8c8", False)

    # Rook moving e1h1 when king is NOT on e1 must NOT be remapped
    rook_fen = "4k3/8/8/8/8/8/8/4R2K w - -"
    rook_line = json.dumps(
        {"fen": rook_fen, "evals": [{"depth": 25, "pvs": [{"cp": 500, "line": "e1h1"}]}]}
    )
    _, _, rec_r = parse_eval_line(rook_line, min_depth=20)
    assert rec_r is not None
    mv0 = int(np.frombuffer(rec_r, dtype="<u2", count=1, offset=34)[0])
    assert mv0 == encode_move_uci("e1h1", False)


def test_build_shards_jsonl_and_zst(tmp_path: Path):
    rows = [
        {
            "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
            "evals": [{"depth": 25, "pvs": [{"cp": 30, "line": "e2e4 e7e5"}]}],
        },
        {
            "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
            "evals": [{"depth": 28, "pvs": [{"cp": 25, "line": "c7c5 g1f3"}]}],
        },
        {
            "fen": "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
            "evals": [{"depth": 12, "pvs": [{"cp": 20, "line": "g1f3"}]}],
        },
    ]
    jsonl = tmp_path / "sample.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Exclude the first FEN as a simulated puzzle position
    out_dir = tmp_path / "shards"
    stats = build_shards(
        jsonl,
        out_dir,
        min_depth=20,
        num_shards=4,
        val_permille=0,
        workers=1,
        excluded_fens={rows[0]["fen"]},
        progress=False,
    )
    assert stats.kept_train == 1
    assert stats.skipped_puzzle == 1
    assert stats.skipped_depth == 1
    shards, valid = open_shards(out_dir)
    assert sum(len(s) for s in shards) == 1
    assert len(valid) == 0

    # Test .zst streaming if zstd CLI is available
    zst_path = tmp_path / "sample.jsonl.zst"
    subprocess.run(["zstd", "-q", "-f", str(jsonl), "-o", str(zst_path)], check=True)
    out_zst = tmp_path / "shards_zst"
    stats_zst = build_shards(
        zst_path, out_zst, min_depth=20, num_shards=4, val_permille=0, workers=2, progress=False
    )
    assert stats_zst.kept_train == 2


def test_transformer_presets_shapes_and_checkpoint(tmp_path: Path):
    for name, cfg in PRESETS.items():
        m = ChessTransformer(cfg)
        n_inf = count_params(m, inference_only=True)
        n_tot = count_params(m, inference_only=False)
        assert n_inf > 0 and n_tot >= n_inf
        if name.startswith("1m"):
            assert 850_000 <= n_inf <= 1_200_000

    # Forward shapes with Smolgen enabled and reply head
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=48, d_pol=16, smolgen_dim=16)
    model = ChessTransformer(cfg).eval()
    board = torch.randint(0, 12, (4, 32), dtype=torch.uint8)
    flags = torch.tensor([0x8F, 0x31, 0x80, 0x00], dtype=torch.uint8)
    pol, val, rep = model(board, flags, return_reply=True)
    assert pol.shape == (4, N_MOVES)
    assert val.shape == (4, cfg.value_bins)
    assert rep.shape == (4, 4096)
    ev = model.expected_value(val)
    assert ev.shape == (4,) and bool(((ev >= 0) & (ev <= 1)).all())

    # HL-Gauss targets sum to 1 and preserve mean in interior
    y = torch.tensor([0.2, 0.5, 0.8])
    dist = hl_gauss_target(y, num_bins=64)
    assert torch.allclose(dist.sum(dim=-1), torch.ones(3), atol=1e-5)
    centers = (torch.arange(64, dtype=torch.float32) + 0.5) / 64
    assert torch.allclose((dist * centers).sum(dim=-1), y, atol=1e-2)

    # Checkpoint round-trip (also test looped transformer + extra inference loops)
    ckpt = tmp_path / "tx.pt"
    save_checkpoint(model, ckpt, name="tiny-tx")
    loaded, meta = load_checkpoint(ckpt)
    assert meta["name"] == "tiny-tx"
    pol2, val2 = loaded(board, flags)
    assert torch.equal(pol, pol2) and torch.equal(val, val2)

    loop_cfg = TransformerConfig(d_model=32, n_layers=2, n_loops=3, n_heads=2, d_ff=48, d_pol=16)
    loop_model = ChessTransformer(loop_cfg).eval()
    lp3, lv3 = loop_model(board, flags)
    lp4, lv4 = loop_model(board, flags, loops=4)
    assert lp3.shape == (4, N_MOVES) and lp4.shape == (4, N_MOVES)
    assert lv3.shape == (4, loop_cfg.value_bins) and lv4.shape == (4, loop_cfg.value_bins)


def test_transformer_bot_registry_and_puzzles(tmp_path: Path):
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=48, d_pol=16)
    ckpt = tmp_path / "tiny_tx.pt"
    save_checkpoint(ChessTransformer(cfg).eval(), ckpt, name="tiny_tx")

    for spec in (
        f"transformer:path={ckpt},device=cpu",
        f"transformer:path={ckpt},device=cpu,top_k=3",
    ):
        bot = make_engine(spec)
        assert isinstance(bot, Engine) and isinstance(bot, TransformerBot)
        board = chess.Board()
        before = board.fen()
        mv = bot.choose(board, Limits())
        assert board.is_legal(mv)
        assert board.fen() == before
        v = bot.evaluate(board)
        assert 0.0 <= v <= 1.0

        # Works inside puzzle evaluator
        puzzle = Puzzle("p", 900, "6k1/5ppp/8/8/8/8/8/RR4K1 b - - 0 1", ("g8h8", "a1a8"))
        res = evaluate_puzzles(bot, [puzzle])
        assert len(res) == 1

    with pytest.raises(ValueError, match="need path="):
        make_engine("transformer")


class _ScriptedNet:
    """Replaces `TransformerBot._forward`: fixed root value, move ranking and child values."""

    def __init__(self, board: chess.Board, ranked: list[str], root: float, child: dict[str, float]):
        self.root_key = pack_board(board)[0].tobytes()
        self.ranked, self.root = ranked, root
        self.child = {}  # packed child board -> opponent's value
        for uci, mover_value in child.items():
            b = board.copy()
            b.push_uci(uci)
            self.child[pack_board(b)[0].tobytes()] = 1.0 - mover_value
        self.board = board.copy()
        self.evaluated = 0

    def __call__(self, boards, flags, *, warped_val=False, with_q=False):
        if len(boards) == 1 and boards[0].tobytes() == self.root_key:
            pol = np.full((1, N_MOVES), -10.0, dtype=np.float32)
            for i, uci in enumerate(self.ranked):
                move = chess.Move.from_uci(uci)
                pol[0, encode_move(move, self.board.turn == chess.BLACK)] = 5.0 - i
            return pol, np.array([self.root], dtype=np.float32)
        self.evaluated += len(boards)
        vals = [self.child.get(b.tobytes(), 0.9) for b in boards]
        return np.zeros((len(boards), N_MOVES), np.float32), np.array(vals, np.float32)


def _shuffled_rook_ending() -> chess.Board:
    """White, a rook up, to move; Ra1 and Rb2 both return to earlier positions."""
    board = chess.Board("6k1/8/8/8/8/8/8/1R4K1 w - - 0 1")
    for uci in ("b1a1", "g8f8", "a1b1", "f8g8", "b1b2", "g8f8", "b2a2", "f8g8"):
        board.push_uci(uci)
    return board


def test_transformer_bot_avoid_repetition(tmp_path: Path):
    ckpt = tmp_path / "tiny_tx.pt"
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=48, d_pol=16)
    save_checkpoint(ChessTransformer(cfg).eval(), ckpt, name="tiny_tx")
    board = _shuffled_rook_ending()
    before = (board.fen(), len(board.move_stack))

    def play(opts, ranked, root, child=None, b=board):
        bot = make_engine(f"transformer:path={ckpt},device=cpu{opts}")
        bot._forward = net = _ScriptedNet(b, ranked, root, child or {})
        return bot.choose(b, Limits()).uci(), net.evaluated

    ranked = ["a2a1", "a2b2", "a2a7", "a2c2", "a2a3"]  # the first two repeat
    on = ",avoid_repetition=1"

    # Single pass: skips repeats only when clearly better, and only when asked
    assert play("", ranked, 0.95) == ("a2a1", 0)
    assert play(on, ranked, 0.95) == ("a2a7", 0)
    assert play(on, ranked, 0.40) == ("a2a1", 0)

    # The rule needs the game's history: the same position without its stack has no repeats
    assert play(on, ranked, 0.95, b=board.copy(stack=False)) == ("a2a1", 0)

    # top_k: repeats score 0.5 and free their slots, so three other moves are still compared
    won = {"a2a1": 0.99, "a2b2": 0.99, "a2a7": 0.80, "a2c2": 0.90, "a2a3": 0.70}
    assert play(",top_k=3", ranked, 0.95, won) == ("a2a1", 3)
    assert play(on + ",top_k=3", ranked, 0.95, won) == ("a2c2", 3)
    # ...and a repeat is still played when everything else is worse than a draw
    lost = {"a2a7": 0.2, "a2c2": 0.3, "a2a3": 0.1}
    assert play(on + ",top_k=3", ranked, 0.95, lost) == ("a2a1", 3)
    # The margin gate must not wave a repeating move through
    assert play(on + ",top_k=3,gate=0.5", ranked, 0.95, won) == ("a2c2", 3)

    assert (board.fen(), len(board.move_stack)) == before
    assert "avoid repetition" in make_engine(f"transformer:path={ckpt},device=cpu{on}").name
    with pytest.raises(ValueError, match="PUCT"):
        make_engine(f"transformer:path={ckpt},device=cpu,nodes=16{on}")


def test_repeating_moves_match_brute_force():
    """When ahead, letting the opponent complete a third repetition counts as repeating too."""
    rng = np.random.default_rng(0)
    only_when_ahead = 0
    for _ in range(30):
        # The king can triangulate, so it can return to a position by a different route
        board = chess.Board("6k1/8/8/8/8/8/7P/R5K1 w - - 0 1")
        shuttle = {chess.G8, chess.F8, chess.G7, chess.A1, chess.B1}
        for _ in range(24):
            moves = list(board.legal_moves)
            before = (board.fen(), len(board.move_stack))
            level = _repeating_moves(board, moves, ahead=False)
            ahead = _repeating_moves(board, moves, ahead=True)
            assert (board.fen(), len(board.move_stack)) == before
            for i, mv in enumerate(moves):
                board.push(mv)
                own, gives = board.is_repetition(2), False
                for reply in list(board.legal_moves):
                    board.push(reply)
                    gives |= board.is_repetition(3)
                    board.pop()
                board.pop()
                assert level[i] == own, mv
                assert ahead[i] == (own or gives), mv
                only_when_ahead += gives and not own
            short = [m for m in moves if {m.from_square, m.to_square} <= shuttle] or moves
            board.push(short[rng.integers(len(short))])
            if board.is_repetition(3) or board.is_game_over():
                break
    assert only_when_ahead > 10


def test_train_transformer_smoke(tmp_path: Path):
    # Create a tiny synthetic dataset of 32 copies of 4 real positions and verify training runs
    base_rows = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "e2e4 e7e5", 30),
        ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -", "c7c5 g1f3", 25),
        ("rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -", "g1f3 d7d6", 35),
        ("6k1/5ppp/8/8/8/8/8/RR4K1 w - -", "a1a8", 9999),
    ]
    jsonl = tmp_path / "train.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for i in range(16):
            for fen, line, cp in base_rows:
                obj = {
                    "fen": fen,
                    "evals": [{"depth": 25 + (i % 3), "pvs": [{"cp": cp, "line": line}]}],
                }
                f.write(json.dumps(obj) + "\n")

    shard_dir = tmp_path / "shards"
    build_shards(
        jsonl,
        shard_dir,
        min_depth=20,
        num_shards=2,
        val_permille=250,
        workers=1,
        progress=False,
    )
    shards, valid = open_shards(shard_dir)
    assert sum(len(s) for s in shards) > 0

    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=48, d_pol=16)
    model = ChessTransformer(cfg)
    ckpt = tmp_path / "trained.pt"
    metrics = train_model(
        model,
        shards,
        valid,
        max_steps=15,
        bs=8,
        lr=3e-3,
        eval_every=15,
        puzzle_eval=0,
        ema_decay=0.99,
        compile_model=False,
        checkpoint_path=ckpt,
        log_path=tmp_path / "history.jsonl",
    )
    assert ckpt.exists()
    assert ckpt.with_stem("trained-last").exists()
    assert "val_top1" in metrics and "val_mae" in metrics

    # Verify Muon optimizer path runs cleanly too
    muon_model = ChessTransformer(cfg)
    muon_metrics = train_model(
        muon_model,
        shards,
        valid,
        max_steps=5,
        bs=8,
        lr=3e-3,
        opt_name="muon",
        eval_every=5,
        puzzle_eval=0,
        compile_model=False,
    )
    assert "val_top1" in muon_metrics

    # Gradient accumulation matches a full-batch step (reply loss off: it is normalised per
    # micro-batch by the count of valid replies, so it differs slightly by design)
    torch.manual_seed(0)
    a = ChessTransformer(cfg)
    b = copy.deepcopy(a)
    for mod, accum in ((a, 1), (b, 2)):
        train_model(
            mod,
            shards,
            valid,
            max_steps=3,
            bs=8,
            lr=3e-3,
            reply_weight=0.0,
            eval_every=0,
            puzzle_eval=0,
            compile_model=False,
            accum=accum,
        )
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(pa, pb, atol=1e-5)
    with pytest.raises(ValueError, match="divide"):
        train_model(ChessTransformer(cfg), shards, valid, max_steps=1, bs=8, accum=3)


def test_prelude_core_coda_recall(tmp_path: Path):
    board = torch.randint(0, 12, (3, 32), dtype=torch.uint8)
    flags = torch.tensor([0x8F, 0x31, 0x80], dtype=torch.uint8)

    # Defaults add no new modules, so older checkpoints keep loading
    plain = ChessTransformer(TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=48))
    assert not any(k.startswith(("prelude.", "coda.", "recall_")) for k in plain.state_dict())
    ckpt_old = tmp_path / "old.pt"
    save_checkpoint(plain.eval(), ckpt_old)
    payload = torch.load(ckpt_old, weights_only=True)
    for key in ("n_prelude", "n_coda", "recall", "loop_emb"):
        del payload["arch"][key]
    torch.save(payload, ckpt_old)
    loaded_old, _ = load_checkpoint(ckpt_old)
    assert torch.equal(loaded_old(board, flags)[0], plain(board, flags)[0])

    for recall in ("none", "add", "concat"):
        cfg = TransformerConfig(
            d_model=32,
            n_prelude=1,
            n_layers=1,
            n_loops=3,
            n_coda=1,
            recall=recall,
            loop_emb=recall == "none",
            n_heads=2,
            d_ff=48,
            d_pol=16,
        )
        assert cfg.effective_depth == 5
        model = ChessTransformer(cfg).eval()
        assert len(model.prelude) == 1 and len(model.blocks) == 1 and len(model.coda) == 1
        pol, val = model(board, flags)
        assert pol.shape == (3, N_MOVES) and val.shape == (3, cfg.value_bins)
        for n in (1, 6):  # fewer and more loops than trained
            p_n, _ = model(board, flags, loops=n)
            assert torch.isfinite(p_n).all()

        ckpt = tmp_path / f"pcc-{recall}.pt"
        save_checkpoint(model, ckpt)
        loaded, _ = load_checkpoint(ckpt)
        assert loaded.cfg == cfg
        assert torch.equal(loaded(board, flags)[0], pol)

    with pytest.raises(ValueError, match="recall"):
        TransformerConfig(recall="bogus")


def test_checkpoint_ignores_unknown_disabled_config_fields(tmp_path: Path):
    """Checkpoints with unknown disabled flags load; active unknown flags fail loudly."""
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=2, d_ff=48, d_pol=16)
    model = ChessTransformer(cfg).eval()
    ckpt = tmp_path / "fwd.pt"
    save_checkpoint(model, ckpt)

    payload = torch.load(ckpt, weights_only=True)
    payload["arch"]["future_experiment_flag"] = False
    payload["arch"]["future_experiment_dim"] = 0
    torch.save(payload, ckpt)
    loaded, _ = load_checkpoint(ckpt)
    assert loaded.cfg == cfg

    payload["arch"]["future_experiment_flag"] = True
    torch.save(payload, ckpt)
    with pytest.raises(ValueError, match="Unsupported checkpoint config fields"):
        load_checkpoint(ckpt)

    q_ckpt = save_quantized_checkpoint(model, tmp_path / "fwd-int6.pt", bits=6)
    q_payload = torch.load(q_ckpt, weights_only=True)
    q_payload["config"]["future_experiment_flag"] = False
    torch.save(q_payload, q_ckpt)
    q_loaded, _ = load_checkpoint(q_ckpt)
    assert q_loaded.cfg.d_model == cfg.d_model

    q_payload["config"]["future_experiment_flag"] = True
    torch.save(q_payload, q_ckpt)
    with pytest.raises(ValueError, match="Unsupported checkpoint config fields"):
        load_checkpoint(q_ckpt)


def test_block_schedule(tmp_path: Path):
    from chess_platform.train.train_transformer import parse_schedule

    assert parse_schedule("0-3*2,4-7*2") == (0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7)
    assert parse_schedule("(0,1-2*2,3)*2") == (0, 1, 2, 1, 2, 3) * 2
    assert parse_schedule("0*2,1*2") == (0, 0, 1, 1)

    board = torch.randint(0, 12, (3, 32), dtype=torch.uint8)
    flags = torch.tensor([0x8F, 0x31, 0x80], dtype=torch.uint8)
    small = dict(d_model=32, n_layers=2, n_heads=2, d_ff=48, d_pol=16)

    # Without step embeddings, a cycle schedule is exactly the plain weight-tied loop.
    looped = ChessTransformer(TransformerConfig(**small, n_loops=2, loop_emb=False)).eval()
    cyc_cfg = TransformerConfig(**small, schedule=[0, 1, 0, 1], loop_emb=False)
    assert cyc_cfg.schedule == (0, 1, 0, 1) and cyc_cfg.effective_depth == 4
    cycle = ChessTransformer(cyc_cfg).eval()
    cycle.load_state_dict(looped.state_dict())
    assert torch.allclose(cycle(board, flags)[0], looped(board, flags)[0], atol=1e-5)

    # Step embeddings: one d_model vector per scheduled step, nothing else added.
    staged_cfg = TransformerConfig(**small, schedule=(0, 0, 1, 1))
    staged = ChessTransformer(staged_cfg).eval()
    assert staged.step_emb.shape == (4, 1, 32)
    assert count_params(staged) - count_params(cycle) == 4 * 32
    pol, val = staged(board, flags)
    assert torch.isfinite(pol).all() and val.shape == (3, staged_cfg.value_bins)
    with pytest.raises(ValueError, match="loops override"):
        staged(board, flags, loops=2)

    ckpt = tmp_path / "staged.pt"
    save_checkpoint(staged, ckpt)
    loaded, _ = load_checkpoint(ckpt)
    assert loaded.cfg == staged_cfg
    assert torch.equal(loaded(board, flags)[0], pol)

    with pytest.raises(ValueError, match="each of the 2 blocks"):
        TransformerConfig(**small, schedule=(0, 0))
    with pytest.raises(ValueError, match="replaces loops"):
        TransformerConfig(**small, schedule=(0, 1), n_loops=2)


def test_relaxed_sharing(tmp_path: Path):
    from chess_platform.train.train_transformer import build_optimizers

    board = torch.randint(0, 12, (3, 32), dtype=torch.uint8)
    flags = torch.tensor([0x8F, 0x31, 0x80], dtype=torch.uint8)
    small = dict(d_model=32, n_layers=2, n_heads=2, d_ff=48, d_pol=16)

    for loop_kw in (dict(n_loops=3), dict(schedule=(0, 1, 0, 1, 0, 1), loop_emb=False)):
        plain = ChessTransformer(TransformerConfig(**small, **loop_kw)).eval()
        cfg = TransformerConfig(**small, **loop_kw, relax_norm_bias=True, relax_rank=2)
        relaxed = ChessTransformer(cfg).eval()
        # visits 2 and 3 per block: 2 norm deltas (32 each), bias (2 x 225), LoRA (4 x 32 x 2)
        assert count_params(relaxed) - count_params(plain) == 2 * 2 * (64 + 450 + 256)
        missing, unexpected = relaxed.load_state_dict(plain.state_dict(), strict=False)
        assert not unexpected and all("relax_" in k for k in missing)
        # zero-initialised corrections: exactly the plain weight-tied model
        assert torch.allclose(relaxed(board, flags)[0], plain(board, flags)[0], atol=1e-5)

        with torch.no_grad():
            for name, prm in relaxed.named_parameters():
                if "relax_" in name:
                    prm.add_(torch.randn_like(prm))
        p_plain = plain(board, flags)[0]
        diff = (relaxed(board, flags)[0] - p_plain).abs().max()
        assert diff > 0.1 * p_plain.abs().max()

        ckpt = tmp_path / "relaxed.pt"
        save_checkpoint(relaxed, ckpt)
        loaded, _ = load_checkpoint(ckpt)
        assert loaded.cfg == cfg
        assert torch.equal(loaded(board, flags)[0], relaxed(board, flags)[0])

    # relax_ deltas stay off Muon; only the LoRA matrices get weight decay
    opts = build_optimizers(relaxed.train(), "muon", 1e-3, 0.1, torch.device("cpu"))
    names = {id(p): n for n, p in relaxed.named_parameters()}
    muon_names = {names[id(p)] for g in opts[0].param_groups for p in g["params"]}
    assert muon_names and not any("relax_" in n for n in muon_names)
    for g in opts[1].param_groups:
        for p in g["params"]:
            n = names[id(p)]
            if "relax_" in n:
                assert (g["weight_decay"] > 0) == ("relax_lora" in n), n

    # blocks that run once get no corrections; a model with no repeats is rejected
    pcc = ChessTransformer(
        TransformerConfig(**small, n_prelude=1, n_loops=2, n_coda=1, relax_norm_bias=True)
    )
    assert not any("relax_" in k for k in pcc.prelude.state_dict())
    assert any("relax_" in k for k in pcc.blocks.state_dict())
    with pytest.raises(ValueError, match="more than once"):
        TransformerConfig(**small, relax_rank=2)


def test_train_with_sampled_loops_uses_muon_on_all_blocks(tmp_path: Path):
    from chess_platform.train.train_transformer import build_optimizers

    cfg = TransformerConfig(
        d_model=32,
        n_prelude=1,
        n_layers=1,
        n_loops=2,
        n_coda=1,
        recall="concat",
        n_heads=2,
        d_ff=48,
        d_pol=16,
    )
    model = ChessTransformer(cfg)
    muon, _adam = build_optimizers(model, "muon", 1e-3, 0.0, torch.device("cpu"))
    muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
    for name, p in model.named_parameters():
        if (
            name.startswith(("prelude.", "coda.", "recall_adapter."))
            and p.ndim == 2
            and "rel_bias" not in name
        ):
            assert id(p) in muon_ids, name

    jsonl = tmp_path / "train.jsonl"
    row = {
        "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
        "evals": [{"depth": 25, "pvs": [{"cp": 30, "line": "e2e4 e7e5"}]}],
    }
    jsonl.write_text((json.dumps(row) + "\n") * 40, encoding="utf-8")
    build_shards(
        jsonl,
        tmp_path / "shards",
        min_depth=20,
        num_shards=2,
        val_permille=200,
        workers=1,
        progress=False,
    )
    shards, valid = open_shards(tmp_path / "shards")
    metrics = train_model(
        model,
        shards,
        valid,
        max_steps=6,
        bs=8,
        opt_name="muon",
        eval_every=6,
        puzzle_eval=0,
        compile_model=False,
        train_loops=(1, 4),
    )
    assert "val_top1" in metrics
    with pytest.raises(ValueError, match="train_loops"):
        train_model(
            ChessTransformer(cfg),
            shards,
            valid,
            max_steps=1,
            bs=8,
            compile_model=False,
            train_loops=(3, 2),
        )


def test_iter_shard_batches_skip_matches_unskipped_pass():
    from chess_platform.train.eval_db import RECORD_DTYPE
    from chess_platform.train.train_transformer import iter_shard_batches

    shards = []
    start = 0
    for n in (37, 50, 13, 41, 29):
        a = np.zeros(n, dtype=RECORD_DTYPE)
        a["cps"][:, 0] = np.arange(start, start + n)  # unique id per row
        shards.append(a)
        start += n
    full_rng = np.random.default_rng(7)
    full = [b["cps"][:, 0].tolist() for b in iter_shard_batches(shards, 8, full_rng, 2)]
    for k in (0, 1, 4, 5, 9, len(full) - 1, len(full)):
        rng = np.random.default_rng(7)
        rest = [b["cps"][:, 0].tolist() for b in iter_shard_batches(shards, 8, rng, 2, skip=k)]
        assert rest == full[k:]
        assert rng.bit_generator.state == full_rng.bit_generator.state


def test_paused_run_resumes_to_identical_weights(tmp_path: Path, monkeypatch):
    import signal

    from chess_platform.train import train_transformer as tt

    jsonl = tmp_path / "train.jsonl"
    fens = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "e2e4 e7e5", 30),
        ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -", "c7c5 g1f3", 25),
        ("6k1/5ppp/8/8/8/8/8/RR4K1 w - -", "a1a8", 9999),
    ]
    with jsonl.open("w", encoding="utf-8") as f:
        for i in range(30):
            fen, line, cp = fens[i % 3]
            obj = {
                "fen": fen,
                "evals": [{"depth": 20 + i % 7, "pvs": [{"cp": cp + i, "line": line}]}],
            }
            f.write(json.dumps(obj) + "\n")
    build_shards(
        jsonl,
        tmp_path / "shards",
        min_depth=20,
        num_shards=3,
        val_permille=100,
        workers=1,
        progress=False,
    )
    shards, valid = open_shards(tmp_path / "shards")
    cfg = TransformerConfig(d_model=32, n_layers=1, n_heads=2, d_ff=48, d_pol=16)
    kw = dict(
        max_steps=12,
        bs=4,
        opt_name="muon",
        eval_every=5,
        puzzle_eval=0,
        ema_decay=0.9,
        compile_model=False,
        seed=3,
    )

    torch.manual_seed(0)
    ref = ChessTransformer(cfg)
    tt.train_model(ref, shards, valid, **kw)

    torch.manual_seed(0)
    model = ChessTransformer(cfg)
    resume = tmp_path / "run-resume.pt"
    real_losses = tt.compute_losses
    calls = {"n": 0}

    def losses_then_signal(*a, **k):
        calls["n"] += 1
        if calls["n"] == 8:  # mid-pass, after the step-5 eval save
            signal.raise_signal(signal.SIGTERM)
        return real_losses(*a, **k)

    monkeypatch.setattr(tt, "compute_losses", losses_then_signal)
    out = tt.train_model(model, shards, valid, resume_path=resume, **kw)
    assert out.get("paused") == 1.0 and resume.exists()
    monkeypatch.setattr(tt, "compute_losses", real_losses)

    torch.manual_seed(123)  # resume must not depend on the fresh model's init
    resumed = ChessTransformer(cfg)
    tt.train_model(resumed, shards, valid, resume_path=resume, **kw)
    assert not resume.exists()
    for (name, a), b in zip(ref.state_dict().items(), resumed.state_dict().values(), strict=True):
        assert torch.allclose(a, b, atol=1e-6), name


def test_grad_ckpt_matches_plain():
    torch.manual_seed(0)
    cfg = TransformerConfig(d_model=32, n_heads=2, n_layers=2, d_ff=48, n_loops=2)
    model = ChessTransformer(cfg).train()
    nib = torch.randint(0, 13, (3, 32, 2), dtype=torch.uint8)
    board = nib[..., 0] | (nib[..., 1] << 4)
    flags = torch.tensor([0x8F, 0x31, 0x80], dtype=torch.uint8)

    def grads(ckpt: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        model.grad_ckpt = ckpt
        model.zero_grad()
        pol, val = model(board, flags)
        (pol.square().mean() + val.square().mean()).backward()
        return pol.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]

    pol0, g0 = grads(False)
    pol1, g1 = grads(True)
    assert torch.allclose(pol0, pol1)
    assert len(g0) == len(g1)
    for a, b in zip(g0, g1, strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_relax_ffn_rank_zero_init_and_roundtrip(tmp_path):
    torch.manual_seed(0)
    plain_cfg = TransformerConfig(d_model=32, n_heads=2, n_layers=2, d_ff=48, schedule=(0, 1, 0, 1))
    relax_cfg = TransformerConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=48,
        schedule=(0, 1, 0, 1),
        relax_norm_bias=True,
        relax_rank=2,
        relax_ffn_rank=3,
    )
    plain = ChessTransformer(plain_cfg).eval()
    relaxed = ChessTransformer(relax_cfg).eval()
    # Copy shared weights so a fresh zero-init relaxed model matches plain exactly
    relaxed.load_state_dict(plain.state_dict(), strict=False)
    nib = torch.randint(0, 13, (2, 32, 2), dtype=torch.uint8)
    board = nib[..., 0] | (nib[..., 1] << 4)
    flags = torch.tensor([0x8F, 0x80], dtype=torch.uint8)
    p0, v0 = plain(board, flags)
    p1, v1 = relaxed(board, flags)
    assert torch.allclose(p0, p1, atol=1e-6)
    assert torch.allclose(v0, v1, atol=1e-6)

    # Gradients reach FFN LoRAs on repeat visit
    relaxed.train()
    p, v = relaxed(board, flags)
    (p.square().mean() + v.square().mean()).backward()
    for blk in relaxed.blocks:
        assert blk.relax_lora_w12b.grad is not None and blk.relax_lora_w12b.grad.abs().sum() > 0
        assert blk.relax_lora_w3b.grad is not None and blk.relax_lora_w3b.grad.abs().sum() > 0

    # Save / load round-trip
    ckpt = tmp_path / "relax_ffn.pt"
    save_checkpoint(relaxed.eval(), ckpt)
    loaded, _ = load_checkpoint(ckpt)
    assert loaded.cfg.relax_ffn_rank == 3
    p2, v2 = loaded(board, flags)
    assert torch.allclose(p1, p2, atol=1e-6)
    assert torch.allclose(v1, v2, atol=1e-6)


def test_avg_pool_gab_and_residual_decay_and_roundtrip(tmp_path):
    torch.manual_seed(0)
    plain_cfg = TransformerConfig(d_model=32, n_heads=2, n_layers=2, d_ff=48, schedule=(0, 1, 0, 1))
    decay_cfg = TransformerConfig(
        d_model=32, n_heads=2, n_layers=2, d_ff=48, schedule=(0, 1, 0, 1), residual_decay=True
    )
    plain = ChessTransformer(plain_cfg).eval()
    decayed = ChessTransformer(decay_cfg).eval()
    decayed.load_state_dict(plain.state_dict(), strict=False)
    nib = torch.randint(0, 13, (2, 32, 2), dtype=torch.uint8)
    board = nib[..., 0] | (nib[..., 1] << 4)
    flags = torch.tensor([0x8F, 0x80], dtype=torch.uint8)
    p0, v0 = plain(board, flags)
    p1, v1 = decayed(board, flags)
    # step_decay initializes to 1.0 -> exact identity
    assert torch.allclose(p0, p1, atol=1e-6)
    assert torch.allclose(v0, v1, atol=1e-6)

    # step_decay gets gradients and zero weight decay
    from chess_platform.train.train_transformer import _decays

    assert not _decays("step_decay", decayed.step_decay)
    decayed.train()
    p, v = decayed(board, flags)
    (p.square().mean() + v.square().mean()).backward()
    assert decayed.step_decay.grad is not None and decayed.step_decay.grad.abs().sum() > 0

    # Avg-pool GAB vs flatten Smolgen
    flat_cfg = TransformerConfig(
        d_model=32, n_heads=2, n_layers=2, d_ff=48, smolgen_dim=16, smolgen_gen=8
    )
    avg_cfg = TransformerConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=48,
        smolgen_dim=16,
        smolgen_gen=8,
        smolgen_pool="avg",
    )
    m_flat = ChessTransformer(flat_cfg).eval()
    m_avg = ChessTransformer(avg_cfg).eval()
    assert count_params(m_avg) < count_params(m_flat)
    pa, va = m_avg(board, flags)
    assert pa.shape == (2, 4168) and va.shape == (2, 64)
    ckpt = tmp_path / "avg_gab.pt"
    save_checkpoint(m_avg, ckpt)
    loaded, _ = load_checkpoint(ckpt)
    assert loaded.cfg.smolgen_pool == "avg"
    pb, vb = loaded(board, flags)
    assert torch.allclose(pa, pb, atol=1e-6)
    assert torch.allclose(va, vb, atol=1e-6)


def test_value_upgrades_wdl_and_q_head_and_bot(tmp_path):
    from chess_platform.engines import Limits, make_engine
    from chess_platform.nn.transformer import hl_gauss_target, unwarp_wp, warp_wp
    from chess_platform.train.train_transformer import compute_losses

    # Logit bin warp round-trip & high resolution in [0.95, 1.00]
    wps = torch.tensor([0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
    u = warp_wp(wps, "logit")
    assert torch.allclose(unwarp_wp(u, "logit"), wps, atol=1e-4)
    assert float(u[-2] - u[-3]) > 2.0 * float(wps[-2] - wps[-3])  # stretched [0.95, 0.99]
    assert float(1.0 - u[-3]) > 3.5 * float(1.0 - wps[-3])  # >3.5x bins in [0.95, 1.00]

    cfg = TransformerConfig(
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=48,
        d_pol=16,
        val_queries=4,
        value_bin_mode="logit",
        use_wdl_head=True,
        use_q_head=True,
    )
    torch.manual_seed(0)
    model = ChessTransformer(cfg)
    assert count_params(model, inference_only=True) < count_params(model, inference_only=False)

    nib = torch.randint(0, 13, (4, 32, 2), dtype=torch.uint8)
    board = nib[..., 0] | (nib[..., 1] << 4)
    flags = torch.tensor([0x8F, 0x80, 0x85, 0x31], dtype=torch.uint8)
    pol, val, aux = model(board, flags, return_reply=True, return_aux=True)
    assert set(aux) == {"reply", "wdl", "q"}
    assert aux["wdl"].shape == (4, 3) and aux["q"].shape == (4, 4168)
    # Expected value stays in [0, 1] and HL-Gauss target in logit space sums to 1
    ev = model.expected_value(val)
    ew = model.expected_score_warped(val)
    assert torch.all((ev >= 0) & (ev <= 1)) and torch.all((ew >= 0) & (ew <= 1))
    assert torch.allclose(hl_gauss_target(wps, 64, mode="logit").sum(-1), torch.ones_like(wps))

    # compute_losses backpropagates through WDL and Q heads
    moves = torch.tensor([[10, 20, NO_MOVE]] * 4, dtype=torch.long)
    cps = torch.tensor([[120.0, -50.0, 0.0]] * 4)
    reply = torch.tensor([5, 6, 7, 8], dtype=torch.long)
    teacher = (
        torch.tensor([[10, 20] + [NO_MOVE] * 6] * 4, dtype=torch.long),
        torch.tensor([[0.7, 0.3] + [0.0] * 6] * 4),
        torch.tensor([[0.6, 0.3, 0.1]] * 4),
    )
    total, *_ = compute_losses(
        model,
        board,
        flags,
        moves,
        cps,
        reply,
        wdl_weight=0.25,
        q_weight=0.5,
        teacher=teacher,
        teacher_policy=1.0,
        teacher_value=0.5,
        teacher_disagree_sf=0.5,
    )
    total.backward()
    assert model.wdl_head.weight.grad is not None and model.wdl_head.weight.grad.abs().sum() > 0
    assert model.q_q.weight.grad is not None and model.q_q.weight.grad.abs().sum() > 0
    assert model.val_proj.weight.grad is not None and model.val_proj.weight.grad.abs().sum() > 0

    # Round-trip + TransformerBot with q_blend, gate, beta
    ckpt = tmp_path / "upgraded.pt"
    save_checkpoint(model.eval(), ckpt)
    bot = make_engine(
        f"transformer:path={ckpt},device=cpu,top_k=3,q_blend=0.2,gate=1.0,beta=0.02"
    )
    mv = bot.choose(chess.Board(), Limits())
    assert mv in chess.Board().legal_moves


def test_wsd_schedule_disagree_mixing_and_prefetch_determinism(tmp_path: Path):
    from chess_platform.train.train_transformer import (
        compute_losses,
        lr_at_step,
        teacher_policy_loss,
        train_model,
    )

    # WSD: warmup -> flat max_lr -> cosine cooldown
    assert lr_at_step(0, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2) == pytest.approx(1e-4)
    assert lr_at_step(10, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2) == pytest.approx(1e-3)
    assert lr_at_step(79, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2) == pytest.approx(1e-3)
    assert lr_at_step(90, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2) < 1e-3
    assert lr_at_step(100, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2) == pytest.approx(2e-5)
    assert lr_at_step(0, 20, 1e-3, 0, schedule="decay") == pytest.approx(1e-3)
    assert lr_at_step(20, 20, 1e-3, 0, schedule="decay") == pytest.approx(2e-5)

    # Disagreement-gated mixing shifts weight ONLY on rows where teacher disagrees with SF
    torch.manual_seed(0)
    cfg = TransformerConfig(d_model=16, n_heads=2, n_layers=1, d_ff=24, d_pol=8)
    m = ChessTransformer(cfg).eval()
    nib = torch.randint(0, 13, (2, 32, 2), dtype=torch.uint8)
    board = nib[..., 0] | (nib[..., 1] << 4)
    flags = torch.tensor([0x80, 0x80], dtype=torch.uint8)
    # Row 0 agrees (both move 10); Row 1 disagrees (SF=10, teacher=25)
    moves = torch.tensor([[10, NO_MOVE, NO_MOVE], [10, NO_MOVE, NO_MOVE]], dtype=torch.long)
    cps = torch.tensor([[100.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    reply = torch.tensor([NO_MOVE, NO_MOVE], dtype=torch.long)
    teacher = (
        torch.tensor([[10] + [NO_MOVE] * 7, [25] + [NO_MOVE] * 7], dtype=torch.long),
        torch.tensor([[1.0] + [0.0] * 7, [1.0] + [0.0] * 7]),
        torch.tensor([[0.6, 0.3, 0.1], [0.6, 0.3, 0.1]]),
    )
    _, pol_loss, _, _ = compute_losses(
        m,
        board,
        flags,
        moves,
        cps,
        reply,
        multipv_tau=0.0,
        teacher=teacher,
        teacher_policy=1.0,
        teacher_disagree_sf=0.5,
    )
    pol_logits, _ = m(board, flags)
    sf_vec = torch.nn.functional.cross_entropy(pol_logits.float(), moves[:, 0], reduction="none")
    t_vec = teacher_policy_loss(pol_logits.float(), teacher[0], teacher[1], reduction="none")
    expected = 0.5 * (t_vec[0] + 0.5 * sf_vec[1] + 0.5 * t_vec[1])
    assert float(pol_loss.detach()) == pytest.approx(float(expected.detach()), rel=1e-5)

    # Async prefetch produces bit-for-bit identical weights to synchronous iteration
    jsonl = tmp_path / "pf.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for i in range(24):
            obj = {
                "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
                "evals": [{"depth": 22, "pvs": [{"cp": 20 + i, "line": "e2e4 e7e5"}]}],
            }
            f.write(json.dumps(obj) + "\n")
    build_shards(
        jsonl,
        tmp_path / "shards",
        min_depth=20,
        num_shards=2,
        val_permille=100,
        workers=1,
        progress=False,
    )
    shards, valid = open_shards(tmp_path / "shards")
    kw = dict(max_steps=8, bs=4, eval_every=4, puzzle_eval=0, compile_model=False, seed=11)
    torch.manual_seed(0)
    m_sync = ChessTransformer(cfg)
    train_model(m_sync, shards, valid, prefetch=False, **kw)
    torch.manual_seed(0)
    m_async = ChessTransformer(cfg)
    train_model(m_async, shards, valid, prefetch=True, **kw)
    for (name, a), b in zip(
        m_sync.state_dict().items(), m_async.state_dict().values(), strict=True
    ):
        assert torch.allclose(a, b, atol=1e-6), name

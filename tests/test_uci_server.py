"""Tests for the UCI engine server (`chess-uci`)."""

from __future__ import annotations

import io

import chess
import numpy as np

from chess_platform.nn.transformer import ChessTransformer, TransformerConfig, save_checkpoint
from chess_platform.uci_server import UciServer


def _tiny_checkpoint(tmp_path, **cfg):
    cfg = TransformerConfig(
        d_model=32, n_layers=2, n_heads=4, d_ff=48, d_pol=16, value_bins=16, **cfg
    )
    model = ChessTransformer(cfg)
    path = tmp_path / "tiny.pt"
    save_checkpoint(model, path, name="tiny-test")
    return path


def test_uci_handshake_and_move(tmp_path):
    ckpt = _tiny_checkpoint(tmp_path)
    out = io.StringIO()
    server = UciServer(ckpt, device="cpu", out=out)

    commands = [
        "uci",
        "isready",
        "ucinewgame",
        "position startpos moves e2e4 e7e5",
        "go movetime 50",
        "quit",
    ]
    server.run(io.StringIO("\n".join(commands) + "\n"))
    lines = out.getvalue().strip().splitlines()

    assert any(line.startswith("id name ") for line in lines)
    assert "uciok" in lines
    assert "readyok" in lines
    assert any(line.startswith("info depth 1 ") and "score cp " in line for line in lines)

    best_lines = [line for line in lines if line.startswith("bestmove ")]
    assert len(best_lines) == 1
    move_uci = best_lines[0].split()[1]
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert board.is_legal(chess.Move.from_uci(move_uci))


def test_uci_fen_and_setoption_topk(tmp_path):
    ckpt = _tiny_checkpoint(tmp_path)
    out = io.StringIO()
    server = UciServer(ckpt, device="cpu", out=out)

    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    commands = [
        "setoption name TopK value 3",
        f"position fen {fen}",
        "go",
        "quit",
    ]
    server.run(io.StringIO("\n".join(commands) + "\n"))
    assert server.bot.top_k == 3
    lines = out.getvalue().strip().splitlines()
    best_line = [line for line in lines if line.startswith("bestmove ")][0]
    move_uci = best_line.split()[1]
    assert chess.Board(fen).is_legal(chess.Move.from_uci(move_uci))


def _best_moves(server, *commands):
    server.out = out = io.StringIO()
    server.run(io.StringIO("\n".join(commands) + "\n"))
    return [ln.split()[1] for ln in out.getvalue().splitlines() if ln.startswith("bestmove ")]


def test_uci_avoid_repetition_uses_the_games_history(tmp_path):
    server = UciServer(_tiny_checkpoint(tmp_path), device="cpu")
    # A won rook ending; the net's favourite move repeats the position after 1. Rb2
    fen = "6k1/8/8/8/8/8/R6P/6K1 w - - 0 1"
    after = "a2b2 g8f8 b2c2 f8g8"
    repeat = chess.Move.from_uci("c2b2")

    def scripted(board):
        moves = list(board.legal_moves)
        return moves, np.array([float(m == repeat) for m in moves], dtype=np.float32), 0.95

    server.bot.policy_scores = scripted
    go = (f"position fen {fen} moves {after}", "go")
    on = "setoption name AvoidRepetition value true"
    assert _best_moves(server, *go) == ["c2b2"]
    (move,) = _best_moves(server, on, *go)
    assert move != "c2b2"
    # The same position without its moves has nothing to repeat
    board = chess.Board(fen)
    for uci in after.split():
        board.push_uci(uci)
    assert _best_moves(server, f"position fen {board.fen()}", "go") == ["c2b2"]
    assert _best_moves(server, on.replace("true", "false"), *go) == ["c2b2"]


def test_uci_q_blend(tmp_path):
    def options(server):
        server.out = io.StringIO()
        server.handle_line("uci")
        return server.out.getvalue()

    server = UciServer(_tiny_checkpoint(tmp_path, use_q_head=True), device="cpu")
    assert "option name QBlend type string default 0\n" in options(server)
    server.handle_line("setoption name QBlend value 0.15")
    assert server.bot.q_blend == 0.15
    assert len(_best_moves(server, "position startpos", "go")) == 1

    # A net without a Q head doesn't offer the option, and ignores it
    server = UciServer(_tiny_checkpoint(tmp_path), device="cpu", avoid_repetition=True)
    assert "QBlend" not in options(server)
    assert "option name AvoidRepetition type check default true" in options(server)
    server.handle_line("setoption name QBlend value 0.15")
    assert server.bot.q_blend == 0.0

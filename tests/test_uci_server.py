"""Tests for the UCI engine server (`chess-uci`)."""

from __future__ import annotations

import io

import chess

from chess_platform.nn.transformer import ChessTransformer, TransformerConfig, save_checkpoint
from chess_platform.uci_server import UciServer


def _tiny_checkpoint(tmp_path):
    cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=4, d_ff=48, d_pol=16, value_bins=16)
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

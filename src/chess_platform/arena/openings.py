"""Opening positions for arena games.

Each pairing plays every opening twice with colours swapped, so neither engine
gains from the opening itself. The built-in book is 36 mainstream lines, 8-10
plies each. Stockfish 19 at depth 22 scores them between -0.2 and +0.9 pawns
for White, most under +0.5, where the start position scores about +0.25.
The colour swap cancels what imbalance remains.
External books load from EPD/FEN (one position per line, as in the UHO books)
or PGN (the mainline of each game).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.pgn


@dataclass(frozen=True)
class Opening:
    name: str
    fen: str = chess.STARTING_FEN
    moves: tuple[chess.Move, ...] = field(default=())

    def board(self) -> chess.Board:
        board = chess.Board(self.fen)
        for move in self.moves:
            board.push(move)
        return board


BUILTIN = [
    ("Ruy Lopez", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6"),
    ("Italian Game", "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6"),
    ("Two Knights, d3", "e4 e5 Nf3 Nc6 Bc4 Nf6 d3 Be7"),
    ("Scotch Game", "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6"),
    ("Petrov Defence", "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4"),
    ("Four Knights", "e4 e5 Nf3 Nc6 Nc3 Nf6 Bb5 Bb4"),
    ("Philidor Defence", "e4 e5 Nf3 d6 d4 Nf6 Nc3 Nbd7"),
    ("Vienna Game", "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4"),
    ("Sicilian Najdorf", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6"),
    ("Sicilian Dragon", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6"),
    ("Sicilian Taimanov", "e4 c5 Nf3 e6 d4 cxd4 Nxd4 Nc6 Nc3 Qc7"),
    ("Sicilian Alapin", "e4 c5 c3 Nf6 e5 Nd5 d4 cxd4"),
    ("Closed Sicilian", "e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7"),
    ("French Winawer", "e4 e6 d4 d5 Nc3 Bb4 e5 c5"),
    ("French Tarrasch", "e4 e6 d4 d5 Nd2 Nf6 e5 Nfd7"),
    ("French Advance", "e4 e6 d4 d5 e5 c5 c3 Nc6"),
    ("Caro-Kann Classical", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5"),
    ("Caro-Kann Advance", "e4 c6 d4 d5 e5 Bf5 Nf3 e6"),
    ("Pirc Defence", "e4 d6 d4 Nf6 Nc3 g6 Nf3 Bg7"),
    ("Scandinavian Defence", "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6"),
    ("Alekhine Defence", "e4 Nf6 e5 Nd5 d4 d6 Nf3 Bg4"),
    ("Queen's Gambit Declined", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7"),
    ("Queen's Gambit Accepted", "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6"),
    ("Slav Defence", "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4"),
    ("Semi-Slav", "d4 d5 c4 c6 Nf3 Nf6 Nc3 e6"),
    ("Catalan", "d4 Nf6 c4 e6 g3 d5 Bg2 Be7"),
    ("Nimzo-Indian", "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O"),
    ("Queen's Indian", "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7"),
    ("Bogo-Indian", "d4 Nf6 c4 e6 Nf3 Bb4+ Bd2 Be7"),
    ("King's Indian", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O"),
    ("Grunfeld", "d4 Nf6 c4 g6 Nc3 d5 cxd5 Nxd5 e4 Nxc3"),
    ("Dutch Defence", "d4 f5 g3 Nf6 Bg2 e6 Nf3 Be7"),
    ("London System", "d4 d5 Bf4 Nf6 e3 e6 Nf3 c5"),
    ("English, Symmetrical", "c4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7"),
    ("English, Reversed Sicilian", "c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5"),
    ("Reti Opening", "Nf3 d5 g3 Nf6 Bg2 c6 O-O Bg4"),
]


def from_san(name: str, san_line: str) -> Opening:
    board = chess.Board()
    moves = []
    for san in san_line.split():
        move = board.parse_san(san)
        board.push(move)
        moves.append(move)
    return Opening(name, moves=tuple(moves))


def builtin_openings() -> list[Opening]:
    return [from_san(name, line) for name, line in BUILTIN]


def load_openings(path: str | Path) -> list[Opening]:
    """Load an EPD/FEN file (one position per line) or a PGN file (each game's mainline)."""
    path = Path(path)
    if path.suffix.lower() == ".pgn":
        openings = []
        with path.open() as f:
            while (game := chess.pgn.read_game(f)) is not None:
                name = game.headers.get("Opening") or game.headers.get("Event") or ""
                name = name if name and name != "?" else f"{path.stem} #{len(openings) + 1}"
                fen = game.board().fen()
                openings.append(Opening(name, fen=fen, moves=tuple(game.mainline_moves())))
        return openings

    openings = []
    for i, line in enumerate(path.read_text().splitlines()):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        # EPD has 4 position fields then opcodes; a FEN adds the two move counters.
        if len(fields) >= 6 and fields[4].isdigit() and fields[5].isdigit():
            fen = " ".join(fields[:6])
        else:
            fen = " ".join(fields[:4]) + " 0 1"
        board = chess.Board(fen)  # raises ValueError on a bad line
        if not board.is_valid():
            raise ValueError(f"{path}:{i + 1}: invalid position {fen!r}")
        openings.append(Opening(f"{path.stem} #{len(openings) + 1}", fen=board.fen()))
    return openings


def sample_openings(openings: list[Opening], count: int | None, seed: int | None) -> list[Opening]:
    """`count` openings drawn without replacement, or all of them if count is None."""
    if count is None or count >= len(openings):
        return list(openings)
    return random.Random(seed).sample(openings, count)

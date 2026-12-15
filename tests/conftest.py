import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def _have_stockfish() -> bool:
    from chess_platform.config import stockfish_path

    try:
        return stockfish_path().exists()
    except FileNotFoundError:
        return False


requires_stockfish = pytest.mark.skipif(not _have_stockfish(), reason="Stockfish not installed")

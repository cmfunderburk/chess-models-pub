"""Piece sprites.

The SVGs are the cburnett set (Colin M.L. Burnett, via Wikimedia Commons; GPL /
BSD / CC BY-SA), as bundled in python-chess's `chess.svg`. pygame-ce rasterises
them at whatever square size we ask for, so the repo carries no image files.
"""

from __future__ import annotations

import io

import chess
import chess.svg
import pygame


def load_piece_images(size: int) -> dict[str, pygame.Surface]:
    """Map each piece symbol ('P', 'n', ...) to a size x size surface."""
    images = {}
    for symbol in "PNBRQKpnbrqk":
        svg = chess.svg.piece(chess.Piece.from_symbol(symbol))
        images[symbol] = pygame.image.load_sized_svg(io.BytesIO(svg.encode()), (size, size))
    return images

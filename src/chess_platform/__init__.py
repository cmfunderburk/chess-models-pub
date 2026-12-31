"""chess-platform: a board, one engine interface, and ways to play games.

The board and rules are python-chess's `chess.Board`, used directly everywhere.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version


def _resolve_version() -> str:
    for dist in ("searchless-chess-transformers", "chess-platform"):
        try:
            return _pkg_version(dist)
        except PackageNotFoundError:
            continue
    return "0.0.0"


__version__ = _resolve_version()

"""Shared centipawn-to-win-probability conversion used by training and DAgger pipelines."""

from __future__ import annotations

import numpy as np

# Lichess centipawn -> win probability scale: sigmoid(0.00368208 * cp)
WP_K = 0.00368208


def win_prob(cp: np.ndarray | float) -> np.ndarray | float:
    """Convert mover-POV centipawns to expected win probability in (0, 1)."""
    return 1.0 / (1.0 + np.exp(-WP_K * np.asarray(cp, dtype=np.float64)))

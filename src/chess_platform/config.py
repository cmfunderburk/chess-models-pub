"""Default paths for external binaries, downloaded checkpoints, datasets, and benchmarks.

Nothing large (weights, datasets, Stockfish binaries) is committed to git. Override any
location via environment variables (`CHESS_STOCKFISH`, `CHESS_PUZZLES`, `CHESS_MODELS_DIR`).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(
    os.environ.get("CHESS_MODELS_DIR", str(REPO_ROOT / "data" / "models"))
).expanduser()
DATASETS_DIR = REPO_ROOT / "data" / "datasets"
BENCHMARKS_DIR = REPO_ROOT / "data" / "benchmarks"
BOOKS_DIR = REPO_ROOT / "data" / "books"
DEFAULT_PUZZLES = BENCHMARKS_DIR / "puzzles.csv"
DEFAULT_EVAL_DB = DATASETS_DIR / "lichess_db_eval.jsonl.zst"
DEFAULT_BOOK = BOOKS_DIR / "lichess-p10-14-300.epd"


def stockfish_path() -> Path:
    """Resolve Stockfish from `$CHESS_STOCKFISH` or `stockfish` on `PATH`."""
    env = os.environ.get("CHESS_STOCKFISH")
    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p
        raise FileNotFoundError(f"CHESS_STOCKFISH points to missing file: {p}")
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "Stockfish not found: set CHESS_STOCKFISH or put `stockfish` on PATH"
    )


def puzzles_path() -> Path:
    """Resolve DeepMind's 10k puzzles CSV from `$CHESS_PUZZLES` or `data/benchmarks/puzzles.csv`."""
    env = os.environ.get("CHESS_PUZZLES")
    path = Path(env).expanduser() if env else DEFAULT_PUZZLES
    if not path.exists():
        raise FileNotFoundError(
            f"puzzles dataset not found at {path}: run `uv run python scripts/download_puzzles.py` "
            "or set CHESS_PUZZLES"
        )
    return path


def resolve_model_path(path_or_id: str | Path) -> Path:
    """Resolve an explicit checkpoint path or a short model ID from `MODELS_DIR`."""
    p = Path(path_or_id).expanduser()
    if p.exists():
        return p
    candidate = MODELS_DIR / (p.name if p.suffix == ".pt" else f"{p.name}.pt")
    if candidate.exists():
        return candidate
    return p

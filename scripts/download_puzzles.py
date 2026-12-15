"""Download DeepMind's 10,000-puzzle test set (`searchless_chess`) to `data/benchmarks/puzzles.csv`.

Usage:
    uv run python scripts/download_puzzles.py
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

PUZZLES_URL = "https://storage.googleapis.com/searchless_chess/data/puzzles.csv"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "puzzles.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download DeepMind's 10k chess puzzles CSV.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Destination CSV path")
    parser.add_argument("--force", action="store_true", help="Re-download if file already exists")
    args = parser.parse_args()

    out = args.out.expanduser().resolve()
    if out.exists() and not args.force:
        print(f"Already exists: {out} ({out.stat().st_size:,} bytes). Pass --force to re-download.")
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    print(f"Downloading {PUZZLES_URL} -> {out} ...")
    urllib.request.urlretrieve(PUZZLES_URL, tmp)
    tmp.replace(out)
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

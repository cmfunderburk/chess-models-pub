"""Download (or verify) published checkpoints listed in `models/manifest.json`.

Usage:
    # List available models and their metrics / sizes
    uv run python scripts/download_models.py --list

    # Download specific models (prefers Hugging Face if configured, else GitHub Releases)
    uv run python scripts/download_models.py lp-8x4r tx-9m-teacher-c2

    # Download a group (`frontier`, `interpretability`, `sub1m-preview`, or `all`)
    uv run python scripts/download_models.py --group frontier

    # Copy & verify from a local directory (e.g. a research checkout or mounted archive)
    uv run python scripts/download_models.py --from-dir ../chess/data/models --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "models" / "manifest.json"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "models"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _print_list(manifest: dict) -> None:
    print(f"{'ID':20s} {'Group':16s} {'Inf Params':>10s} {'Size':>7s} {'10k Pz':>7s} {'Elo':>6s}")
    print("-" * 74)
    for m in manifest["models"]:
        pz = m["metrics"].get("puzzles_10k")
        elo = m["metrics"].get("elo_single_pass")
        pz_s = f"{pz:.2f}%" if pz is not None else "—"
        elo_s = str(elo) if elo is not None else "—"
        size_mb = m["size_bytes"] / 1e6
        print(
            f"{m['id']:20s} {m['group']:16s} {m['params_inference']:>10,d} "
            f"{size_mb:>5.1f}MB {pz_s:>7s} {elo_s:>6s}"
        )


def _pick_url(entry: dict, source: str) -> str | None:
    urls = entry.get("urls", {})
    if source == "huggingface":
        return urls.get("huggingface")
    if source == "github":
        return urls.get("github_release")
    # auto: prefer Hugging Face when configured, else GitHub Releases
    return urls.get("huggingface") or urls.get("github_release")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify milestone checkpoints.")
    parser.add_argument("models", nargs="*", help="Model IDs to fetch (see --list)")
    parser.add_argument("--list", action="store_true", help="Print the model catalog and exit")
    parser.add_argument(
        "--group",
        choices=("frontier", "interpretability", "sub1m-preview"),
        help="Download all models in a catalog group",
    )
    parser.add_argument("--all", action="store_true", help="Download every model in manifest.json")
    parser.add_argument(
        "--source",
        choices=("auto", "github", "huggingface"),
        default="auto",
        help="Download mirror preference (default: auto)",
    )
    parser.add_argument(
        "--from-dir",
        type=Path,
        default=None,
        help="Copy checkpoints from a local directory instead of downloading over HTTP",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Target models dir")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args(argv)

    manifest = _load_manifest()
    if args.list or (not args.models and not args.group and not args.all):
        _print_list(manifest)
        return 0

    by_id = {m["id"]: m for m in manifest["models"]}
    selected: list[dict] = []
    if args.all:
        selected = list(manifest["models"])
    else:
        if args.group:
            selected.extend(m for m in manifest["models"] if m["group"] == args.group)
        for mid in args.models:
            if mid not in by_id:
                print(
                    f"Unknown model id: {mid!r}. Run with --list to see valid IDs.",
                    file=sys.stderr,
                )
                return 2
            if by_id[mid] not in selected:
                selected.append(by_id[mid])

    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for entry in selected:
        dst = out_dir / entry["file"]
        expected = entry["sha256"]
        if dst.exists() and not args.force:
            actual = _sha256(dst)
            if actual == expected:
                print(f"[ok]   {entry['id']:20s} already verified at {dst}")
                continue
            print(f"[warn] {entry['id']:20s} checksum mismatch at {dst}; re-fetching...")

        if args.from_dir is not None:
            src = args.from_dir.expanduser().resolve() / entry["file"]
            if not src.exists():
                print(f"[miss] {entry['id']:20s} not found in {src}", file=sys.stderr)
                return 1
            shutil.copy2(src, dst)
        else:
            url = _pick_url(entry, args.source)
            if not url:
                print(
                    f"[skip] {entry['id']:20s} has no remote URL in models/manifest.json "
                    "yet. Publish a GitHub Release or Hugging Face repo and re-run "
                    "`sync_public.py --github-repo ...` (or pass --from-dir).",
                    file=sys.stderr,
                )
                return 1
            tmp = dst.with_suffix(".pt.tmp")
            print(f"[get]  {entry['id']:20s} <- {url}")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dst)

        actual = _sha256(dst)
        if actual != expected:
            print(
                f"[fail] {entry['id']:20s} sha256 mismatch: "
                f"expected {expected[:12]}, got {actual[:12]}",
                file=sys.stderr,
            )
            return 1
        print(f"[ok]   {entry['id']:20s} verified ({dst.stat().st_size / 1e6:.2f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

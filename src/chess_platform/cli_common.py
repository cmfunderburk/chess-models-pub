"""Command-line pieces shared by the entry points."""

from __future__ import annotations

import argparse

from .engines import Limits


def add_limit_args(parser: argparse.ArgumentParser, default_movetime: float) -> None:
    group = parser.add_argument_group(
        "per-move budget", f"default: --movetime {default_movetime} if none is given"
    )
    group.add_argument("--movetime", type=float, default=None, help="seconds per move")
    group.add_argument("--depth", type=int, default=None, help="search depth per move")
    group.add_argument("--nodes", type=int, default=None, help="nodes per move")
    parser.set_defaults(_default_movetime=default_movetime)


def limits_from_args(args: argparse.Namespace) -> Limits:
    limits = Limits(movetime=args.movetime, depth=args.depth, nodes=args.nodes)
    return Limits(movetime=args._default_movetime) if limits.is_empty() else limits

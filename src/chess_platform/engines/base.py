"""The Engine protocol: one interface implemented by every computer player."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import chess


def pick_device(device: str = "auto"):
    """Select a PyTorch device (`auto` prefers CUDA, then MPS, then CPU)."""
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    return torch.device(device)


@dataclass(frozen=True)
class Limits:
    """A per-move budget. Engines honour what they can and ignore the rest.

    Searchless neural engines ignore time limits; UCI engines pass them through as `go`.
    If several fields are set, the engine stops at whichever limit it reaches first.
    """

    movetime: float | None = None  # seconds
    depth: int | None = None
    nodes: int | None = None

    def is_empty(self) -> bool:
        return self.movetime is None and self.depth is None and self.nodes is None


@runtime_checkable
class Engine(Protocol):
    """A computer player.

    `choose` receives a board with its full move history, so engines can see repetitions.
    It may push and pop moves while thinking but must hand the board back as it found it.
    """

    name: str

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move: ...

    def new_game(self) -> None: ...

    def close(self) -> None: ...


class BaseEngine:
    """Convenience base class: no-op lifecycle hooks and context-manager support."""

    name: str = "engine"

    def choose(self, board: chess.Board, limits: Limits) -> chess.Move:
        raise NotImplementedError

    def new_game(self) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r}>"

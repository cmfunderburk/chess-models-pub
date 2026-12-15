"""Round-robin scheduling and parallel game execution.

Players are identified by their engine spec strings (`greedy`,
`stockfish:skill=3`), which are unique where engine names might not be. Specs
are also what worker processes need to build their own engines, since engine
objects (subprocesses, threads) can't be sent between processes.
"""

from __future__ import annotations

import itertools
import multiprocessing
import queue
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass

from ..engines import Engine, Limits, make_engine
from ..game import GameRecord, play_game
from .openings import Opening


@dataclass(frozen=True)
class GameSpec:
    round: int  # 1-based position in the schedule
    white: str
    black: str
    opening: Opening
    limits: Limits
    max_plies: int | None = None


@dataclass
class GameResult:
    spec: GameSpec
    record: GameRecord
    seconds: float

    @property
    def white_score(self) -> float | None:
        return {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(self.record.result)


def round_robin(
    players: list[str],
    openings: list[Opening],
    limits: Limits,
    max_plies: int | None = None,
) -> list[GameSpec]:
    """Every pair plays every opening twice, once with each colour.

    Openings are the outer loop, so a run stopped early still has balanced
    coverage of every pairing.
    """
    if len(set(players)) != len(players):
        raise ValueError("duplicate player specs")
    games = []
    for opening in openings:
        for a, b in itertools.combinations(players, 2):
            for white, black in ((a, b), (b, a)):
                games.append(GameSpec(len(games) + 1, white, black, opening, limits, max_plies))
    return games


# ---- running games -------------------------------------------------------

# Engines live per process, built on first use and reused across games.
_ENGINES: dict[str, Engine] = {}


def _engine(spec: str) -> Engine:
    if spec not in _ENGINES:
        _ENGINES[spec] = make_engine(spec)
    return _ENGINES[spec]


def close_engines() -> None:
    while _ENGINES:
        _, engine = _ENGINES.popitem()
        engine.close()


def run_game(game: GameSpec) -> GameResult:
    t0 = time.perf_counter()
    record = play_game(
        _engine(game.white),
        _engine(game.black),
        start_fen=game.opening.fen,
        opening=game.opening.moves,
        limits=game.limits,
        max_plies=game.max_plies,
    )
    return GameResult(game, record, time.perf_counter() - t0)


def _worker(tasks, results) -> None:
    """Worker process: play games from `tasks` until the None sentinel arrives.

    Engines must be closed before the process exits. python-chess runs each
    engine's event loop in a non-daemon thread, and Python waits for those
    threads *before* running atexit handlers, so an atexit cleanup would
    deadlock.
    """
    try:
        while (game := tasks.get()) is not None:
            try:
                results.put((game.round, run_game(game), None))
            except Exception:
                results.put((game.round, None, traceback.format_exc()))
    except KeyboardInterrupt:
        pass
    finally:
        close_engines()


def run_games(
    games: list[GameSpec],
    *,
    workers: int = 1,
    on_result: Callable[[GameResult], None] | None = None,
) -> list[GameResult]:
    """Play `games`. Returns results in schedule order.

    `on_result` is called as each game finishes, in completion order. workers=1
    plays in this process, which is easiest to debug. More workers run in
    separate processes, so pure-Python engines use several cores. A game that
    raises stops the run with a RuntimeError carrying the worker's traceback.
    """
    results: list[GameResult] = []

    def collect(result: GameResult) -> None:
        results.append(result)
        if on_result is not None:
            on_result(result)

    if workers <= 1:
        try:
            for game in games:
                collect(run_game(game))
        finally:
            close_engines()
        return results

    # spawn, not fork: fresh interpreters, nothing inherited from this one's threads.
    context = multiprocessing.get_context("spawn")
    tasks, done = context.Queue(), context.Queue()
    for game in games:
        tasks.put(game)
    processes = [
        context.Process(target=_worker, args=(tasks, done), daemon=True)
        for _ in range(min(workers, len(games)))
    ]
    for process in processes:
        tasks.put(None)
        process.start()
    try:
        while len(results) < len(games):
            try:
                round_, result, error = done.get(timeout=1.0)
            except queue.Empty:
                if not any(p.is_alive() for p in processes):
                    raise RuntimeError(
                        f"workers exited with {len(games) - len(results)} games unplayed"
                    ) from None
                continue
            if error is not None:
                raise RuntimeError(f"game {round_} failed in a worker:\n{error}")
            collect(result)
        for process in processes:
            process.join(timeout=30)
    finally:
        # Normally a no-op. On error or Ctrl-C, stop whatever is still running.
        # Each engine subprocess quits when its parent's pipe closes.
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=5)
    return sorted(results, key=lambda r: r.spec.round)

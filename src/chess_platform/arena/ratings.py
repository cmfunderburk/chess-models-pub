"""Elo ratings from game results: a Bradley-Terry maximum-likelihood fit.

The model: player i scores against player j with expected score

    p_ij = 1 / (1 + 10 ** ((R_j - R_i) / 400))

and a draw counts as half a win, the way Elo and Ordo treat draws. Results
only determine rating *differences*, so the scale is pinned either by an
anchor player with a fixed rating or by setting the mean rating to zero.

Two practical details:
- **Prior.** A player who wins every game has an infinite MLE rating. Each pair
  that actually played gets `prior_draws` virtual draws (BayesElo does
  something similar), which keeps every rating finite and barely moves
  well-measured ones.
- **No white advantage term.** Arena schedules play each opening with both
  colours, so the first-move edge cancels within each pairing.

Error bars come from the curvature of the log-likelihood at the optimum (the
Fisher information). They are relative to the anchor, which has none, or to
the mean.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

ELO_PER_NAT = 400 / math.log(10)  # Elo points per unit of natural log-odds


@dataclass
class Rating:
    player: str
    rating: float
    stderr: float  # one standard error in Elo
    games: int
    wins: int
    draws: int
    losses: int

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0


def expected_score(rating_diff: float) -> float:
    """Expected score for the player `rating_diff` Elo stronger."""
    return 1 / (1 + 10 ** (-rating_diff / 400))


def fit_ratings(
    results: Iterable[tuple[str, str, float]],
    *,
    anchor: str | None = None,
    anchor_rating: float = 0.0,
    prior_draws: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> list[Rating]:
    """Fit ratings from (white, black, white's score) triples. Returns best first.

    With `anchor`, that player is fixed at `anchor_rating`. Without one, the
    mean rating is `anchor_rating`.
    """
    games: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])  # (n, score of a)
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # wins, draws, losses
    for white, black, score in results:
        if white == black:
            raise ValueError(f"{white} played itself")
        if score not in (0.0, 0.5, 1.0):
            raise ValueError(f"score must be 0, 0.5 or 1, not {score}")
        a, b = sorted((white, black))
        games[a, b][0] += 1
        games[a, b][1] += score if a == white else 1 - score
        for player, s in ((white, score), (black, 1 - score)):
            tally[player][0 if s == 1 else 1 if s == 0.5 else 2] += 1

    players = sorted(tally)
    if anchor is not None and anchor not in tally:
        raise ValueError(f"anchor {anchor!r} has no games")
    if not players:
        return []
    _check_connected(players, games)

    index = {p: i for i, p in enumerate(players)}
    n = len(players)
    pairs = [
        (index[a], index[b], count + prior_draws, score + prior_draws / 2)
        for (a, b), (count, score) in games.items()
    ]

    # Newton's method on log-odds strengths q (rating = q * ELO_PER_NAT).
    # The log-likelihood is concave, so this converges from q = 0.
    free = [i for i in range(n) if anchor is None or i != index[anchor]]
    q = np.zeros(n)
    for _ in range(max_iter):
        grad, hess = _derivatives(q, pairs, n)
        if anchor is None:
            # The likelihood is flat along "add the same constant to everyone".
            # The pseudo-inverse picks the step with no component in that direction.
            step = np.linalg.pinv(-hess) @ grad
        else:
            step = np.zeros(n)
            sub = np.ix_(free, free)
            step[free] = np.linalg.solve(-hess[sub], grad[free])
        step = np.clip(step, -2.0, 2.0)  # damp the first steps when results are lopsided
        q += step
        if np.max(np.abs(step)) < tol:
            break

    _, hess = _derivatives(q, pairs, n)
    variance = np.zeros(n)
    if anchor is None:
        q -= q.mean()
        variance = np.diag(np.linalg.pinv(-hess))
    elif free:
        variance[free] = np.diag(np.linalg.inv(-hess[np.ix_(free, free)]))
        q -= q[index[anchor]]

    ratings = [
        Rating(
            player=p,
            rating=anchor_rating + q[i] * ELO_PER_NAT,
            stderr=math.sqrt(max(variance[i], 0.0)) * ELO_PER_NAT,
            games=sum(tally[p]),
            wins=tally[p][0],
            draws=tally[p][1],
            losses=tally[p][2],
        )
        for i, p in enumerate(players)
    ]
    return sorted(ratings, key=lambda r: -r.rating)


def _derivatives(
    q: np.ndarray, pairs: list[tuple[int, int, float, float]], n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian of the log-likelihood in log-odds units."""
    grad = np.zeros(n)
    hess = np.zeros((n, n))
    for i, j, count, score_i in pairs:
        p = 1 / (1 + math.exp(q[j] - q[i]))
        g = score_i - count * p
        w = count * p * (1 - p)
        grad[i] += g
        grad[j] -= g
        hess[i, i] -= w
        hess[j, j] -= w
        hess[i, j] += w
        hess[j, i] += w
    return grad, hess


def _check_connected(players: list[str], games: dict[tuple[str, str], list[float]]) -> None:
    parent = {p: p for p in players}

    def find(p: str) -> str:
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    for a, b in games:
        parent[find(a)] = find(b)
    groups = {find(p) for p in players}
    if len(groups) > 1:
        raise ValueError(
            "players fall into separate groups that never played each other, "
            "so their ratings can't be compared"
        )


def format_table(ratings: list[Rating]) -> str:
    width = max([len(r.player) for r in ratings] + [6])
    lines = [
        f"{'#':>3}  {'player':<{width}}  {'elo':>6}  {'±95%':>5}  "
        f"{'games':>5}  {'score':>6}  {'+':>4} {'=':>4} {'-':>4}"
    ]
    for rank, r in enumerate(ratings, 1):
        lines.append(
            f"{rank:>3}  {r.player:<{width}}  {r.rating:>6.0f}  {1.96 * r.stderr:>5.0f}  "
            f"{r.games:>5}  {100 * r.score:>5.1f}%  {r.wins:>4} {r.draws:>4} {r.losses:>4}"
        )
    return "\n".join(lines)


def format_score_matrix(results: Iterable[tuple[str, str, float]], ratings: list[Rating]) -> str:
    """Row player's score against each column player, in rating order."""
    scores: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for white, black, score in results:
        scores[white, black][0] += score
        scores[white, black][1] += 1
        scores[black, white][0] += 1 - score
        scores[black, white][1] += 1
    order = [r.player for r in ratings]
    width = max([len(p) for p in order] + [6])
    header = f"{'':>3}  {'':<{width}}" + "".join(
        f"  {f'#{i}':>5}" for i in range(1, len(order) + 1)
    )
    lines = [header]
    for i, row in enumerate(order, 1):
        cells = []
        for col in order:
            points, n = scores.get((row, col), (0.0, 0))
            cells.append("    -" if row == col or not n else f"{100 * points / n:>4.0f}%")
        lines.append(f"{i:>3}  {row:<{width}}" + "".join(f"  {c:>5}" for c in cells))
    return "\n".join(lines)

import random

import pytest

from chess_platform.arena.ratings import expected_score, fit_ratings, format_table


def by_player(ratings):
    return {r.player: r for r in ratings}


def test_expected_score():
    assert expected_score(0) == 0.5
    assert expected_score(400) == pytest.approx(10 / 11)
    assert expected_score(-400) == pytest.approx(1 / 11)


def test_even_results_give_equal_ratings_with_mean_zero():
    results = [("a", "b", 1.0)] * 5 + [("b", "a", 1.0)] * 5 + [("a", "b", 0.5)] * 4
    r = by_player(fit_ratings(results))
    assert r["a"].rating == pytest.approx(0, abs=1e-6)
    assert r["b"].rating == pytest.approx(0, abs=1e-6)
    assert (r["a"].wins, r["a"].draws, r["a"].losses) == (5, 4, 5)


def test_recovers_known_ratings():
    true = {"a": 0.0, "b": 150.0, "c": 400.0}
    rng = random.Random(0)
    results = []
    for x in true:
        for y in true:
            if x == y:
                continue
            for _ in range(1500):
                p = expected_score(true[x] - true[y])
                results.append((x, y, 1.0 if rng.random() < p else 0.0))
    fitted = by_player(fit_ratings(results, anchor="a", anchor_rating=0.0))
    assert fitted["a"].rating == 0.0 and fitted["a"].stderr == 0.0
    for player in ("b", "c"):
        assert abs(fitted[player].rating - true[player]) < 3 * fitted[player].stderr
        assert 0 < fitted[player].stderr < 30


def test_anchor_sets_the_scale():
    results = [("a", "b", 1.0), ("b", "a", 0.0), ("a", "b", 0.5)]
    plain = by_player(fit_ratings(results))
    anchored = by_player(fit_ratings(results, anchor="b", anchor_rating=1500))
    assert anchored["b"].rating == 1500
    gap = plain["a"].rating - plain["b"].rating
    assert anchored["a"].rating - anchored["b"].rating == pytest.approx(gap)


def test_perfect_score_stays_finite():
    ratings = by_player(fit_ratings([("a", "b", 1.0)] * 10))
    assert 0 < ratings["a"].rating < 1000
    assert ratings["a"].rating == pytest.approx(-ratings["b"].rating)


def test_bad_inputs():
    with pytest.raises(ValueError, match="separate groups"):
        fit_ratings([("a", "b", 1.0), ("c", "d", 0.5)])
    with pytest.raises(ValueError):
        fit_ratings([("a", "a", 1.0)])
    with pytest.raises(ValueError):
        fit_ratings([("a", "b", 0.7)])
    with pytest.raises(ValueError):
        fit_ratings([("a", "b", 1.0)], anchor="z")
    assert fit_ratings([]) == []


def test_format_table():
    table = format_table(fit_ratings([("alpha", "beta", 1.0), ("beta", "alpha", 0.5)]))
    assert table.splitlines()[1].split()[1] == "alpha"

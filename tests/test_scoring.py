"""WIS must match the interval-score definition (Bracher et al. 2021) exactly."""
import numpy as np

from respcast.scoring import Q, wis, wis_decomposed, pairwise_relative


def wis_interval_form(q, y):
    taus = Q
    med = q[11]
    total = 0.5 * abs(y - med)
    for i in range(11):
        a = 2 * taus[i]
        l, u = q[i], q[22 - i]
        IS = (u - l) + 2 / a * max(l - y, 0) + 2 / a * max(y - u, 0)
        total += a / 2 * IS
    return total / 11.5


def test_wis_matches_interval_form():
    rng = np.random.default_rng(0)
    for _ in range(500):
        q = np.sort(rng.gamma(2, 50, 23)); y = rng.gamma(2, 50)
        assert np.isclose(wis(q[None], np.array([y]))[0], wis_interval_form(q, y))


def test_decomposition_sums():
    rng = np.random.default_rng(1)
    q = np.sort(rng.normal(100, 20, (50, 23)), 1); y = rng.normal(100, 30, 50)
    d, o, u = wis_decomposed(q, y)
    assert np.allclose(d + o + u, wis(q, y))


def test_perfect_point_forecast_is_zero():
    q = np.full((1, 23), 42.0)
    assert wis(q, np.array([42.0]))[0] == 0


def test_pairwise_baseline_is_one():
    import pandas as pd
    rows = []
    for m, s in [("base", 2.0), ("good", 1.0), ("bad", 4.0)]:
        for r in range(5):
            rows.append(dict(model=m, reference_date=r, location="01", horizon=0, wis=s))
    res = pairwise_relative(pd.DataFrame(rows), "base").set_index("model")["rel_wis"]
    assert np.isclose(res["base"], 1) and np.isclose(res["good"], .5) and np.isclose(res["bad"], 2)

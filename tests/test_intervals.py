import numpy as np
import pytest

from forecast import intervals as I
from forecast import metrics as X


def test_negative_binomial_quantiles_are_calibrated_on_simulated_data():
    rng = np.random.default_rng(7)
    n_items, mu, k = 400, 6.0, 2.0
    history = rng.negative_binomial(k, k / (k + mu), size=(n_items, 2000))
    stats_ = I.item_stats(history, np.ones(n_items))
    point = np.full((n_items, 28), mu)
    q = I.negative_binomial_quantiles(point, stats_, "daily")
    future = rng.negative_binomial(k, k / (k + mu), size=(n_items, 28))
    for tau in (0.8, 0.95):
        assert X.coverage(future, q[tau]) == pytest.approx(tau, abs=0.03)


def test_negative_binomial_falls_back_to_poisson_when_not_overdispersed():
    history = np.tile([2, 2, 2, 2, 2, 2, 2], (1, 30))  # variance zero
    stats_ = I.item_stats(history, np.ones(1))
    q = I.negative_binomial_quantiles(np.full((1, 28), 2.0), stats_, "daily")
    assert q[0.5][0, 0] == 2  # Poisson(2) median


def test_zero_forecast_gives_zero_quantiles():
    history = np.random.default_rng(0).poisson(3, size=(2, 200))
    stats_ = I.item_stats(history, np.ones(2))
    q = I.negative_binomial_quantiles(np.zeros((2, 28)), stats_, "weekly")
    assert all((v == 0).all() for v in q.values())


def test_empirical_quantiles_recover_residual_spread():
    rng = np.random.default_rng(3)
    n_items = 200
    history = rng.poisson(10, size=(n_items, 300))
    stats_ = I.item_stats(history, np.ones(n_items))
    folds = []
    for _ in range(4):
        actual = rng.poisson(10, size=(n_items, 28)).astype(float)
        folds.append({"actual": actual, "point": np.full((n_items, 28), 10.0), "stats": stats_})
    pool = I.ResidualPool.from_folds(folds, "weekly")
    q = pool.quantiles(np.full((n_items, 28), 10.0), stats_)
    future = X.weekly(rng.poisson(10, size=(n_items, 28)))
    assert X.coverage(future, q[0.9]) == pytest.approx(0.9, abs=0.03)
    # quantiles are whole units and increase with tau
    assert (q[0.98] >= q[0.8]).all()
    assert np.array_equal(q[0.95], np.round(q[0.95]))


def test_bands_split_items_into_quartiles():
    level = np.arange(1, 101, dtype=float)
    counts = np.bincount(I.bands(level), minlength=I.N_BANDS)
    assert counts.tolist() == [25, 25, 25, 25]


def test_level_has_a_floor():
    stats_ = I.item_stats(np.zeros((1, 200), dtype=int), np.ones(1))
    assert stats_.level[0] == I.MIN_LEVEL

import numpy as np
import pandas as pd
import pytest

from forecast import metrics as X


def _scales(sales: np.ndarray, prices: float | np.ndarray = 1.0) -> X.Scales:
    df = pd.DataFrame(sales, index=[f"i{k}" for k in range(len(sales))])
    df.columns = range(1, sales.shape[1] + 1)
    price = pd.DataFrame(np.broadcast_to(prices, sales.shape).astype(float), index=df.index)
    price.columns = df.columns
    first = pd.Series(1, index=df.index)
    return X.compute_scales(df, first, price)


def test_perfect_forecast_scores_zero():
    rng = np.random.default_rng(1)
    history = rng.poisson(5, size=(4, 100))
    actual = rng.poisson(5, size=(4, 28)).astype(float)
    assert X.wrmsse(actual, actual, _scales(history)) == 0
    assert X.mae(actual, actual) == 0


def test_scale_starts_at_first_sale():
    # Leading zeros before the first sale must not enter the scale.
    with_lead = np.array([[0] * 50 + [2, 4] * 25])
    without = np.array([[2, 4] * 25])
    assert _scales(with_lead).squared[0] == pytest.approx(_scales(without).squared[0])
    assert _scales(without).squared[0] == pytest.approx(4.0)


def test_rmsse_matches_hand_calculation():
    history = np.array([[1, 3, 1, 3, 1]])  # one-day changes of 2, so scale = 4
    actual = np.array([[2.0, 2.0]])
    forecast = np.array([[4.0, 0.0]])  # squared errors 4 and 4
    assert X.rmsse(actual, forecast, _scales(history))[0] == pytest.approx(1.0)


def test_weights_are_last_28_days_dollar_sales():
    history = np.zeros((2, 60))
    history[0, -28:] = 1  # 28 units at price 1
    history[1, -28:] = 1  # 28 units at price 3
    history[:, :32] = 5  # earlier sales do not count
    prices = np.array([[1.0], [3.0]])
    s = _scales(history, prices)
    assert s.weights == pytest.approx([0.25, 0.75])


def test_items_without_recent_sales_get_no_weight():
    history = np.ones((2, 60))
    history[1, -28:] = 0
    s = _scales(history.astype(int))
    assert s.weights[1] == 0
    actual = np.ones((2, 28))
    forecast = actual.copy()
    forecast[1] += 100  # error on a zero-weight item does not move the score
    assert X.wrmsse(actual, forecast, s) == 0


def test_bias_sign():
    actual = np.array([[10.0, 10.0]])
    assert X.bias(actual, actual * 1.1) == pytest.approx(0.1)
    assert X.bias(actual, actual * 0.9) == pytest.approx(-0.1)


def test_pinball_is_asymmetric():
    actual = np.array([10.0])
    assert X.pinball(actual, np.array([8.0]), 0.9)[0] == pytest.approx(1.8)
    assert X.pinball(actual, np.array([12.0]), 0.9)[0] == pytest.approx(0.2)


def test_weekly_sums_blocks_of_seven():
    daily = np.arange(28, dtype=float)[None, :]
    assert X.weekly(daily).tolist() == [[21.0, 70.0, 119.0, 168.0]]


def test_coverage():
    actual = np.array([[1, 2, 3, 4]])
    assert X.coverage(actual, np.array([[2, 2, 2, 2]])) == 0.5

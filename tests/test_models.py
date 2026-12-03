import numpy as np
import pandas as pd
import pytest

from forecast import data as D
from forecast import models as M
from forecast import pipeline as P


def _history(cutoff=400, n_items=3, seed=0) -> D.History:
    rng = np.random.default_rng(seed)
    n_cal = cutoff + D.HORIZON
    days = np.arange(1, n_cal + 1)
    dates = pd.date_range("2011-01-29", periods=n_cal)
    calendar = pd.DataFrame(
        {
            "d": days,
            "date": dates,
            "wm_yr_wk": 11101 + (days - 1) // 7,
            "wday": (days - 1) % 7 + 1,
            "month": dates.month,
            "event_type_1": np.where(days % 50 == 0, "Sporting", None),
            "snap_CA": (dates.day <= 10).astype(int),
        }
    )
    items = pd.Index([f"FOODS_3_{i:03d}" for i in range(n_items)])
    sales = pd.DataFrame(rng.poisson(4, size=(n_items, cutoff)), index=items, columns=days[:cutoff])
    price = pd.DataFrame(2.0, index=items, columns=days)
    first_day = pd.Series(1, index=items)
    first_day.iloc[-1] = 100  # one item launched later
    price.iloc[-1, :99] = np.nan
    sales.iloc[-1, :99] = 0
    return D.History(cutoff, sales, calendar, price, first_day)


def test_features_use_only_sales_at_least_28_days_old():
    h = _history()
    target_day = 300
    base = M.build_features(h, h.items, h.cutoff + D.HORIZON)
    changed = _history()
    changed.sales.loc[:, target_day - 27 :] += 50  # everything newer than 28 days
    alt = M.build_features(changed, changed.items, changed.cutoff + D.HORIZON)
    cols = [c for c in M.feature_columns(base) if c != "item"]
    row = base["day"] == target_day
    pd.testing.assert_frame_equal(
        base.loc[row, cols].reset_index(drop=True), alt.loc[row, cols].reset_index(drop=True)
    )


def test_future_rows_exist_for_the_whole_horizon():
    h = _history()
    frame = M.build_features(h, h.items, h.cutoff + D.HORIZON)
    future = frame[frame["day"] > h.cutoff]
    assert len(future) == len(h.items) * D.HORIZON
    assert future["lag_28"].notna().all()


def test_prelaunch_days_are_not_training_rows():
    h = _history()
    frame = M.build_features(h, h.items, h.cutoff)
    late = frame[frame["item"] == h.items[-1]]
    assert late["day"].min() == 100


def test_items_with_short_history_use_fallback():
    h = _history(cutoff=120)
    h.first_day.iloc[-1] = 100  # 21 days on sale at the cut-off
    assert h.items[-1] not in M.modelled_items(h)
    fallback = M._fallback(h, h.items[-1:])
    assert fallback[0, 0] == pytest.approx(h.sales.iloc[-1, 99:].mean())


def _backtest(scores: dict[str, list[float]]) -> dict:
    rows = []
    for model, values in scores.items():
        for origin, v in zip(D.FOLD_ORIGINS, values, strict=True):
            rows.append({"origin": origin, "model": model, "wrmsse": v})
    return {"folds": rows}


def test_selection_prefers_lowest_mean(tmp_path):
    ctx = P.Context(tmp_path, tmp_path)
    result = P.select(
        ctx,
        _backtest(
            {
                "seasonal_naive": [1.0] * 5,
                "moving_average": [0.9] * 5,
                "lightgbm": [0.7] * 5,
            }
        ),
    )
    assert result["chosen"] == "lightgbm"


def test_selection_breaks_near_ties_towards_simpler_model(tmp_path):
    ctx = P.Context(tmp_path, tmp_path)
    result = P.select(
        ctx,
        _backtest(
            {
                "seasonal_naive": [1.0] * 5,
                "moving_average": [0.805] * 5,
                "lightgbm": [0.80] * 5,
            }
        ),
    )
    assert result["chosen"] == "moving_average"


def test_selection_requires_beating_naive_in_four_folds(tmp_path):
    ctx = P.Context(tmp_path, tmp_path)
    result = P.select(
        ctx,
        _backtest(
            {
                "seasonal_naive": [1.0, 1.0, 1.0, 1.0, 1.0],
                "lightgbm": [0.2, 0.2, 0.2, 1.1, 1.1],  # best mean, wins only 3
                "moving_average": [0.9] * 5,
            }
        ),
    )
    assert result["chosen"] == "moving_average"

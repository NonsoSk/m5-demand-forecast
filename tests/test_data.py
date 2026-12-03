import numpy as np
import pandas as pd
import pytest

from forecast import data as D


def _calendar(n: int = D.N_CALENDAR_DAYS) -> pd.DataFrame:
    dates = pd.date_range("2011-01-29", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11101 + np.arange(n) // 7,
            "weekday": dates.day_name(),
            "wday": (np.arange(n) % 7) + 1,
            "month": dates.month,
            "year": dates.year,
            "event_name_1": None,
            "event_type_1": None,
            "event_name_2": None,
            "event_type_2": None,
            "snap_CA": 0,
            "snap_TX": 0,
            "snap_WI": 0,
        }
    )


def test_calendar_gets_day_index():
    cal = D.prepare_calendar(_calendar())
    assert cal["d"].iloc[0] == 1 and cal["d"].iloc[-1] == D.N_CALENDAR_DAYS


def test_calendar_gap_is_rejected():
    cal = _calendar().drop(index=100).reset_index(drop=True)
    cal = pd.concat([cal, _calendar().tail(1)], ignore_index=True)
    with pytest.raises(D.DataValidationError):
        D.prepare_calendar(cal)


def test_calendar_wrong_start_is_rejected():
    cal = _calendar()
    cal["date"] = pd.date_range("2011-01-30", periods=len(cal)).strftime("%Y-%m-%d")
    with pytest.raises(D.DataValidationError):
        D.prepare_calendar(cal)


def test_zero_runs_ignore_leading_and_trailing_zeros():
    series = np.array([0, 0, 3, 0, 0, 0, 1, 0, 2, 0, 0])
    assert D.zero_runs(series) == [3, 1]


@pytest.mark.parametrize(
    "series, expected",
    [
        (np.array([5, 5, 6, 5, 5, 6, 5, 5]), "smooth"),
        (np.array([1, 20, 1, 30, 2, 25, 1, 40]), "erratic"),
        (np.array([0, 0, 5, 0, 0, 5, 0, 0, 6, 0, 0, 5]), "intermittent"),
        (np.array([0, 0, 1, 0, 0, 30, 0, 0, 2, 0, 0, 40]), "lumpy"),
    ],
)
def test_demand_classes(series, expected):
    assert D.classify_demand(series)[0] == expected


def _write_slice(tmp_path, n_items=3):
    cal = D.prepare_calendar(_calendar())
    days = np.arange(1, D.N_DAYS + 1)
    sales = pd.DataFrame(
        np.ones((n_items, D.N_DAYS), dtype=np.int32),
        index=pd.Index([f"FOODS_3_{i:03d}" for i in range(n_items)], name="item_id"),
        columns=days.astype(str),
    )
    prices = pd.DataFrame(
        [(item, wk, 2.0) for item in sales.index for wk in cal["wm_yr_wk"].unique()],
        columns=["item_id", "wm_yr_wk", "sell_price"],
    )
    sales.reset_index().to_parquet(tmp_path / "sales.parquet", index=False)
    cal.to_parquet(tmp_path / "calendar.parquet", index=False)
    prices.to_parquet(tmp_path / "prices.parquet", index=False)


def test_history_stops_at_cutoff(tmp_path):
    _write_slice(tmp_path)
    history = D.load_history(tmp_path, 1773)
    assert history.sales.columns.max() == 1773
    # calendar and prices are known in advance and are returned in full
    assert history.daily_price.shape[1] == D.N_CALENDAR_DAYS


def test_test_window_is_locked(tmp_path):
    _write_slice(tmp_path)
    with pytest.raises(D.TestWindowLocked):
        D.load_history(tmp_path, D.LAST_TRAIN_DAY + 1)
    unlocked = D.load_history(tmp_path, D.N_DAYS, unlock_test=True)
    assert unlocked.sales.columns.max() == D.N_DAYS


def test_fold_origins_end_at_last_training_day():
    origins = D.FOLD_ORIGINS
    assert np.diff(origins).tolist() == [D.HORIZON] * (len(origins) - 1)
    assert origins[-1] + D.HORIZON == D.LAST_TRAIN_DAY

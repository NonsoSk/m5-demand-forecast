"""Point forecasts.

Every model takes a `History` and returns an items x 28 array of daily forecasts
for the days after the cut-off, clipped at zero.

Items with fewer than `MIN_HISTORY` days on sale at the cut-off are not modelled:
they get the mean of whatever on-sale history they have (zero if none), the same
under every model. In the folds used here these items carry almost no dollar
weight; the count is reported.
"""

from __future__ import annotations

import os
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import TSB, AutoETS, CrostonSBA, SeasonalNaive, WindowAverage

from .data import HORIZON, STATE_SNAP, History

MIN_HISTORY = 56
SEED = 20260417
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

STAT_MODELS = ("seasonal_naive", "moving_average", "croston_sba", "tsb", "auto_ets")
ALL_MODELS = STAT_MODELS + ("lightgbm",)

MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "moving_average": "28-day moving average",
    "croston_sba": "Croston (SBA)",
    "tsb": "TSB",
    "auto_ets": "AutoETS",
    "lightgbm": "LightGBM",
}

# Simplicity order, used to break ties under the selection rule (simplest first).
COMPLEXITY = {name: rank for rank, name in enumerate(ALL_MODELS)}


def modelled_items(history: History) -> pd.Index:
    days_on_sale = history.cutoff - history.first_day + 1
    return history.items[days_on_sale >= MIN_HISTORY]


def _fallback(history: History, items: pd.Index) -> np.ndarray:
    out = np.zeros((len(items), HORIZON))
    for i, item in enumerate(items):
        start = int(history.first_day[item])
        if start <= history.cutoff:
            out[i] = history.sales.loc[item, start:].mean()
    return out


def _long(history: History, items: pd.Index) -> pd.DataFrame:
    frames = []
    for item in items:
        start = int(history.first_day[item])
        y = history.sales.loc[item, start:]
        frames.append(pd.DataFrame({"unique_id": item, "ds": y.index.astype(int), "y": y.values}))
    return pd.concat(frames, ignore_index=True)


def _assemble(history: History, fitted: pd.DataFrame, column: str) -> np.ndarray:
    """Place forecasts for modelled items, and the fallback for the rest, in the
    order of `history.items`."""
    out = pd.DataFrame(
        _fallback(history, history.items), index=history.items, columns=range(1, HORIZON + 1)
    )
    if len(fitted):
        fitted = fitted.copy()
        fitted["h"] = fitted["ds"] - history.cutoff
        wide = fitted.pivot(index="unique_id", columns="h", values=column)
        out.loc[wide.index] = wide.to_numpy()
    return np.clip(out.to_numpy(dtype=float), 0, None)


def _statsforecast_model(name: str, params: dict | None):
    params = params or {}
    if name == "seasonal_naive":
        return SeasonalNaive(season_length=7, alias=name)
    if name == "moving_average":
        return WindowAverage(window_size=28, alias=name)
    if name == "croston_sba":
        return CrostonSBA(alias=name)
    if name == "tsb":
        return TSB(
            alpha_d=params.get("alpha_d", 0.1), alpha_p=params.get("alpha_p", 0.1), alias=name
        )
    if name == "auto_ets":
        return AutoETS(season_length=7, model="ZZZ", alias=name)
    raise ValueError(name)


def forecast_statistical(
    history: History, names: tuple[str, ...], params: dict | None = None
) -> dict[str, np.ndarray]:
    """Fit the per-item statistical models in one pass."""
    params = params or {}
    items = modelled_items(history)
    df = _long(history, items)
    models = [_statsforecast_model(n, params.get(n)) for n in names]
    sf = StatsForecast(models=models, freq=1, n_jobs=N_JOBS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc = sf.forecast(h=HORIZON, df=df)
    fc = fc.reset_index() if "unique_id" not in fc.columns else fc
    return {n: _assemble(history, fc, n) for n in names}


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

LAGS = (28, 35, 42, 49, 56)
WINDOWS = (7, 28, 56, 112)
TRAIN_DAYS = 3 * 364
CATEGORICAL = ("item", "event_type", "wday")

LGB_FIXED = {
    "objective": "tweedie",
    "learning_rate": 0.03,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "verbosity": -1,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
}
LGB_DEFAULT = {"tweedie_variance_power": 1.2, "num_leaves": 63, "num_rounds": 800}


def _calendar_features(history: History) -> pd.DataFrame:
    cal = history.calendar.set_index("d")
    event = cal["event_type_1"].fillna("none")
    out = pd.DataFrame(
        {
            "wday": cal["wday"].astype(int),
            "month": cal["month"].astype(int),
            "mday": cal["date"].dt.day.astype(int),
            "event_type": event,
            "event_any": (event != "none").astype(int),
            "snap": cal[STATE_SNAP].astype(int),
        }
    )
    # days until the next event, capped at two weeks
    days = cal.index.to_numpy()
    event_days = days[(event != "none").to_numpy()]
    nxt = np.searchsorted(event_days, days)
    gap = np.where(
        nxt < len(event_days), event_days[np.minimum(nxt, len(event_days) - 1)] - days, 99
    )
    out["days_to_event"] = np.minimum(gap, 14)
    return out


def build_features(history: History, items: pd.Index, last_day: int) -> pd.DataFrame:
    """Feature rows for every item and every day up to `last_day`.

    Every sales feature is lagged by at least 28 days, so the rows for the 28 days
    after the cut-off use only sales up to the cut-off.
    """
    n_cols = last_day
    sales = history.sales.loc[items].reindex(columns=range(1, n_cols + 1)).to_numpy(dtype=float)
    first = history.first_day.loc[items].to_numpy()
    days = np.arange(1, n_cols + 1)
    on_sale = days[None, :] >= first[:, None]
    sales = np.where(on_sale, sales, np.nan)  # pre-launch days are missing, not zero

    frame = pd.DataFrame(sales.T)  # days x items, for rolling along time
    shifted = frame.shift(28)
    feats: dict[str, np.ndarray] = {}
    for lag in LAGS:
        feats[f"lag_{lag}"] = frame.shift(lag).to_numpy().T
    for w in WINDOWS:
        feats[f"mean_{w}"] = shifted.rolling(w, min_periods=1).mean().to_numpy().T
    feats["std_28"] = shifted.rolling(28, min_periods=7).std().to_numpy().T
    feats["zero_share_28"] = (
        (shifted == 0)
        .astype(float)
        .where(shifted.notna())
        .rolling(28, min_periods=7)
        .mean()
        .to_numpy()
        .T
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN before launch
        feats["same_wday_mean_4"] = np.nanmean(
            np.stack([feats[f"lag_{lag}"] for lag in (28, 35, 42, 49)]), axis=0
        )
    feats["days_on_sale"] = np.where(on_sale, days[None, :] - first[:, None] + 1, np.nan)

    price = history.daily_price.loc[items, 1:n_cols].to_numpy(dtype=float)
    price_frame = pd.DataFrame(price.T)
    feats["price"] = price
    feats["price_rel_mean"] = price / price_frame.expanding(min_periods=1).mean().to_numpy().T
    feats["price_rel_max"] = price / price_frame.expanding(min_periods=1).max().to_numpy().T
    feats["price_change_7"] = price / price_frame.shift(7).to_numpy().T - 1

    n_items = len(items)
    out = pd.DataFrame({k: v.ravel() for k, v in feats.items()})
    out.insert(0, "day", np.tile(days, n_items))
    out.insert(0, "item", np.repeat(np.asarray(items), n_cols))
    out["y"] = np.where(
        on_sale, history.sales.loc[items].reindex(columns=days).to_numpy(), np.nan
    ).ravel()
    out["on_sale"] = on_sale.ravel()

    cal = _calendar_features(history).loc[days]
    for col in cal.columns:
        out[col] = np.tile(cal[col].to_numpy(), n_items)
    out = out[out["on_sale"]].drop(columns="on_sale")
    out["item"] = pd.Categorical(out["item"], categories=list(items))
    out["event_type"] = pd.Categorical(
        out["event_type"], categories=["none", "Cultural", "National", "Religious", "Sporting"]
    )
    out["wday"] = pd.Categorical(out["wday"], categories=range(1, 8))
    return out.reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in ("day", "y")]


def fit_lightgbm(history: History, params: dict | None = None) -> tuple[lgb.Booster, pd.DataFrame]:
    """Fit on the last `TRAIN_DAYS` days of history. Returns the booster and the
    feature rows for the 28 days after the cut-off."""
    params = {**LGB_DEFAULT, **(params or {})}
    items = modelled_items(history)
    frame = build_features(history, items, history.cutoff + HORIZON)
    train = frame[(frame["day"] > history.cutoff - TRAIN_DAYS) & (frame["day"] <= history.cutoff)]
    future = frame[frame["day"] > history.cutoff]
    cols = feature_columns(frame)
    booster_params = {
        **LGB_FIXED,
        "tweedie_variance_power": params["tweedie_variance_power"],
        "num_leaves": params["num_leaves"],
        "num_threads": N_JOBS,
    }
    dataset = lgb.Dataset(
        train[cols], label=train["y"], categorical_feature=list(CATEGORICAL), free_raw_data=False
    )
    booster = lgb.train(booster_params, dataset, num_boost_round=params["num_rounds"])
    return booster, future


def predict_lightgbm(
    history: History, booster: lgb.Booster, future: pd.DataFrame, num_rounds: int | None = None
) -> np.ndarray:
    cols = feature_columns(future)
    pred = booster.predict(future[cols], num_iteration=num_rounds)
    fitted = pd.DataFrame(
        {
            "unique_id": future["item"].astype(str).to_numpy(),
            "ds": future["day"].to_numpy(),
            "lightgbm": pred,
        }
    )
    return _assemble(history, fitted, "lightgbm")


def forecast_lightgbm(history: History, params: dict | None = None) -> np.ndarray:
    params = {**LGB_DEFAULT, **(params or {})}
    booster, future = fit_lightgbm(history, params)
    return predict_lightgbm(history, booster, future, params["num_rounds"])

"""Accuracy measures.

Arrays are items x horizon. Scales and weights are computed from the training
history of each fold only, so a fold's score uses nothing after its origin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

QUANTILES = (0.5, 0.8, 0.9, 0.95, 0.98)
WEIGHT_DAYS = 28


@dataclass(frozen=True)
class Scales:
    """Per-item scaling quantities from one training history."""

    squared: np.ndarray  # mean squared one-day change, for RMSSE
    absolute: np.ndarray  # mean absolute one-day change, for scaled pinball
    absolute_weekly: np.ndarray  # mean absolute week-on-week change of weekly totals
    weights: np.ndarray  # dollar sales over the last 28 days, summing to 1


def compute_scales(sales: pd.DataFrame, first_day: pd.Series, daily_price: pd.DataFrame) -> Scales:
    """M5 scales and weights.

    Scales use each item's history from its first sale, as in M5. Weights are dollar
    sales over the last 28 days of the history.
    """
    values = sales.to_numpy(dtype=float)
    cutoff = values.shape[1]
    n = len(values)
    squared = np.zeros(n)
    absolute = np.zeros(n)
    absolute_weekly = np.zeros(n)
    for i, row in enumerate(values):
        nonzero = np.flatnonzero(row)
        start = nonzero[0] if len(nonzero) else cutoff - 1
        y = row[start:]
        diffs = np.diff(y)
        squared[i] = np.mean(diffs**2) if len(diffs) else np.nan
        absolute[i] = np.mean(np.abs(diffs)) if len(diffs) else np.nan
        # weekly totals aligned to end at the cut-off
        n_weeks = len(y) // 7
        if n_weeks >= 2:
            weekly = y[len(y) - 7 * n_weeks :].reshape(n_weeks, 7).sum(axis=1)
            absolute_weekly[i] = np.mean(np.abs(np.diff(weekly)))
        else:
            absolute_weekly[i] = np.nan

    window = slice(cutoff - WEIGHT_DAYS, cutoff)
    price = daily_price.loc[sales.index].to_numpy()[:, window]
    dollars = np.nansum(values[:, window] * price, axis=1)
    weights = dollars / dollars.sum()
    return Scales(squared, absolute, absolute_weekly, weights)


def _valid(scale: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.isfinite(scale) & (scale > 0) & (weights > 0)


def rmsse(actual: np.ndarray, forecast: np.ndarray, scales: Scales) -> np.ndarray:
    mse = np.mean((actual - forecast) ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(mse / scales.squared)


def wrmsse(actual: np.ndarray, forecast: np.ndarray, scales: Scales) -> float:
    """Item-level WRMSSE. Items with no sales in the weighting window carry zero
    weight; their weight is not redistributed."""
    ok = _valid(scales.squared, scales.weights)
    w = scales.weights[ok] / scales.weights[ok].sum()
    return float(np.sum(w * rmsse(actual, forecast, scales)[ok]))


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Mean error over mean actual. Positive means over-forecasting."""
    return float(np.sum(forecast - actual) / np.sum(actual))


def total_errors(actual: np.ndarray, forecast: np.ndarray) -> dict:
    """Errors on the department total per day.

    WAPE (total absolute error over total actual) rather than MAPE: the store is
    closed on Christmas Day, and a day with near-zero sales makes MAPE meaningless.
    """
    a = actual.sum(axis=0)
    f = forecast.sum(axis=0)
    return {
        "mae": float(np.mean(np.abs(a - f))),
        "wape": float(np.sum(np.abs(a - f)) / np.sum(a)),
        "bias": float((f - a).sum() / a.sum()),
    }


def pinball(actual: np.ndarray, quantile_forecast: np.ndarray, tau: float) -> np.ndarray:
    diff = actual - quantile_forecast
    return np.maximum(tau * diff, (tau - 1) * diff)


def scaled_pinball(
    actual: np.ndarray,
    quantile_forecasts: dict[float, np.ndarray],
    scale: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Weighted scaled pinball loss, averaged over quantiles and horizon (M5
    uncertainty style, item level). `scale` is daily or weekly to match `actual`."""
    ok = _valid(scale, weights)
    w = weights[ok] / weights[ok].sum()
    per_item = np.mean(
        [pinball(actual, q, tau).mean(axis=1) for tau, q in quantile_forecasts.items()], axis=0
    )
    return float(np.sum(w * per_item[ok] / scale[ok]))


def coverage(actual: np.ndarray, upper: np.ndarray) -> float:
    """Share of outcomes at or below an upper quantile."""
    return float(np.mean(actual <= upper))


def weekly(values: np.ndarray) -> np.ndarray:
    """Items x 28 days to items x 4 weeks."""
    n_items, horizon = values.shape
    return values.reshape(n_items, horizon // 7, 7).sum(axis=2)

"""Demand quantiles around a point forecast, for single days and for weeks.

Two methods, compared on the backtest (plan, section 6):

* Empirical scaled residuals. Errors from past folds are divided by each item's
  recent demand level, pooled within volume bands, and their quantiles added back
  to the point forecast after rescaling.
* Negative binomial. Demand is negative binomial with the point forecast as mean
  and a per-item dispersion estimated from recent history.

Both return integer quantiles, since demand is a count and a stock level is a
whole number of units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .metrics import QUANTILES, weekly

LEVEL_DAYS = 112
N_BANDS = 4
MIN_LEVEL = 1 / 28  # one unit a month, so items with no recent sales still get a scale


@dataclass
class ItemStats:
    """Per-item quantities from the history before one origin."""

    level: np.ndarray  # mean daily units over the last LEVEL_DAYS on-sale days
    daily_mean: np.ndarray
    daily_var: np.ndarray
    weekly_mean: np.ndarray
    weekly_var: np.ndarray


def item_stats(sales: np.ndarray, first_day: np.ndarray) -> ItemStats:
    """`sales` is items x days up to the origin; `first_day` is 1-based."""
    n_items, cutoff = sales.shape
    level = np.empty(n_items)
    dm, dv, wm, wv = (np.full(n_items, np.nan) for _ in range(4))
    for i in range(n_items):
        start = max(int(first_day[i]) - 1, cutoff - LEVEL_DAYS)
        recent = sales[i, start:].astype(float)
        if len(recent) == 0:
            level[i] = MIN_LEVEL
            continue
        level[i] = max(recent.mean(), MIN_LEVEL)
        dm[i], dv[i] = recent.mean(), recent.var(ddof=1) if len(recent) > 1 else np.nan
        n_weeks = len(recent) // 7
        if n_weeks >= 4:
            weeks = recent[len(recent) - 7 * n_weeks :].reshape(n_weeks, 7).sum(axis=1)
            wm[i], wv[i] = weeks.mean(), weeks.var(ddof=1)
    return ItemStats(level, dm, dv, wm, wv)


def bands(level: np.ndarray) -> np.ndarray:
    """Volume band (0 = lowest) from quartiles of the demand level at this origin."""
    edges = np.quantile(level, np.linspace(0, 1, N_BANDS + 1)[1:-1])
    return np.searchsorted(edges, level, side="right")


def _aggregate(values: np.ndarray, period: str) -> np.ndarray:
    return weekly(values) if period == "weekly" else values


def _scale(level: np.ndarray, period: str) -> np.ndarray:
    return level * (7 if period == "weekly" else 1)


@dataclass
class ResidualPool:
    """Scaled residuals by band, collected from one or more folds."""

    period: str
    residuals: dict[int, np.ndarray]

    @classmethod
    def from_folds(cls, folds: list[dict], period: str) -> ResidualPool:
        """Each fold dict holds `actual`, `point` (items x 28) and `stats` (ItemStats)."""
        collected: dict[int, list[np.ndarray]] = {b: [] for b in range(N_BANDS)}
        for fold in folds:
            actual = _aggregate(fold["actual"], period)
            point = _aggregate(fold["point"], period)
            scale = _scale(fold["stats"].level, period)
            band = bands(fold["stats"].level)
            scaled = (actual - point) / scale[:, None]
            for b in range(N_BANDS):
                collected[b].append(scaled[band == b].ravel())
        return cls(period, {b: np.concatenate(v) for b, v in collected.items()})

    def quantiles(self, point: np.ndarray, stats_: ItemStats) -> dict[float, np.ndarray]:
        point = _aggregate(point, self.period)
        scale = _scale(stats_.level, self.period)[:, None]
        band = bands(stats_.level)
        out = {}
        for tau in QUANTILES:
            offset = np.array([np.quantile(self.residuals[b], tau) for b in range(N_BANDS)])
            q = point + offset[band][:, None] * scale
            out[tau] = np.ceil(np.clip(q, 0, None) - 1e-9)
        return out


def negative_binomial_quantiles(
    point: np.ndarray, stats_: ItemStats, period: str
) -> dict[float, np.ndarray]:
    """Quantiles of a negative binomial with mean equal to the point forecast.

    The dispersion k (variance = mu + mu^2 / k) comes from the item's recent history
    by the method of moments. Where the history is not over-dispersed the
    distribution is taken as Poisson.
    """
    mu = _aggregate(point, period)
    if period == "weekly":
        m, v = stats_.weekly_mean, stats_.weekly_var
    else:
        m, v = stats_.daily_mean, stats_.daily_var
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where((v > m) & (m > 0), m**2 / (v - m), np.inf)
    k = np.broadcast_to(k[:, None], mu.shape)
    poisson = ~np.isfinite(k)
    out = {}
    for tau in QUANTILES:
        q = np.zeros_like(mu)
        pos = mu > 0
        nb = pos & ~poisson
        kk = k[nb]
        q[nb] = stats.nbinom.ppf(tau, kk, kk / (kk + mu[nb]))
        po = pos & poisson
        q[po] = stats.poisson.ppf(tau, mu[po])
        out[tau] = q
    return out

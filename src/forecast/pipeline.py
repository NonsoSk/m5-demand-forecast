"""The stages of the forecast, in the order the plan fixes.

1. tune       hyperparameters on the first two folds only
2. backtest   every model on all five folds
3. select     apply the selection rule
4. intervals  compare the two interval methods for the chosen model
5. test       refit on d_1..d_1913 and score once on d_1914..d_1941
6. final      refit on everything and forecast the next 28 days

Each stage writes its results to `outputs/` and later stages read them, so the
test stage can be shown to run only after the choice was written down.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import intervals as I
from . import metrics as X
from . import models as M

SERVICE_LEVELS = (0.9, 0.95, 0.98)
TUNING_FOLDS = D.FOLD_ORIGINS[:2]
TSB_GRID = {"alpha_d": (0.05, 0.1, 0.2, 0.3), "alpha_p": (0.05, 0.1, 0.2, 0.3)}
LGB_GRID = {"tweedie_variance_power": (1.1, 1.3, 1.5), "num_leaves": (31, 127)}
LGB_ROUNDS = tuple(range(200, 1601, 200))
TIE_TOLERANCE = 0.01
MIN_FOLDS_BEATING_BASELINE = 4
COVERAGE_TOLERANCE = 0.03


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default) + "\n")


def _default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


def _read(path: Path):
    return json.loads(Path(path).read_text())


class Context:
    def __init__(self, processed: Path, outputs: Path):
        self.processed = Path(processed)
        self.outputs = Path(outputs)
        self.outputs.mkdir(parents=True, exist_ok=True)

    def fold(self, origin: int, unlock_test: bool = False) -> dict:
        history = D.load_history(self.processed, origin, unlock_test=unlock_test)
        scales = X.compute_scales(history.sales, history.first_day, history.daily_price)
        stats_ = I.item_stats(history.sales.to_numpy(), history.first_day.to_numpy())
        fold = {"origin": origin, "history": history, "scales": scales, "stats": stats_}
        last = origin + D.HORIZON
        if last <= D.N_DAYS:
            fold["actual"] = D.load_actuals(self.processed, origin + 1, last).to_numpy(float)
        return fold


# ---------------------------------------------------------------------------
# 1. Tuning
# ---------------------------------------------------------------------------


def tune(ctx: Context) -> dict:
    tsb_scores: dict[tuple, list[float]] = {}
    lgb_scores: dict[tuple, list[float]] = {}
    for origin in TUNING_FOLDS:
        fold = ctx.fold(origin)
        _log(f"tuning fold d_{origin}")
        for a_d, a_p in itertools.product(TSB_GRID["alpha_d"], TSB_GRID["alpha_p"]):
            fc = M.forecast_statistical(
                fold["history"], ("tsb",), {"tsb": {"alpha_d": a_d, "alpha_p": a_p}}
            )["tsb"]
            tsb_scores.setdefault((a_d, a_p), []).append(
                X.wrmsse(fold["actual"], fc, fold["scales"])
            )
        for power, leaves in itertools.product(
            LGB_GRID["tweedie_variance_power"], LGB_GRID["num_leaves"]
        ):
            params = {
                "tweedie_variance_power": power,
                "num_leaves": leaves,
                "num_rounds": max(LGB_ROUNDS),
            }
            booster, future = M.fit_lightgbm(fold["history"], params)
            for rounds in LGB_ROUNDS:
                fc = M.predict_lightgbm(fold["history"], booster, future, rounds)
                lgb_scores.setdefault((power, leaves, rounds), []).append(
                    X.wrmsse(fold["actual"], fc, fold["scales"])
                )
            _log(f"  lightgbm power={power} leaves={leaves} done")

    tsb_best = min(tsb_scores, key=lambda k: np.mean(tsb_scores[k]))
    lgb_best = min(lgb_scores, key=lambda k: np.mean(lgb_scores[k]))
    result = {
        "folds": list(TUNING_FOLDS),
        "tsb": {"alpha_d": tsb_best[0], "alpha_p": tsb_best[1]},
        "lightgbm": {
            "tweedie_variance_power": lgb_best[0],
            "num_leaves": lgb_best[1],
            "num_rounds": lgb_best[2],
        },
        "tsb_grid": [
            {"alpha_d": k[0], "alpha_p": k[1], "wrmsse": float(np.mean(v))}
            for k, v in tsb_scores.items()
        ],
        "lightgbm_grid": [
            {
                "tweedie_variance_power": k[0],
                "num_leaves": k[1],
                "num_rounds": k[2],
                "wrmsse": float(np.mean(v)),
            }
            for k, v in lgb_scores.items()
        ],
    }
    _write(ctx.outputs / "tuning.json", result)
    return result


# ---------------------------------------------------------------------------
# 2. Backtest
# ---------------------------------------------------------------------------


def fit_all(fold: dict, tuning: dict, names=M.ALL_MODELS) -> dict[str, np.ndarray]:
    history = fold["history"]
    stat = [n for n in names if n in M.STAT_MODELS]
    out = M.forecast_statistical(history, tuple(stat), {"tsb": tuning["tsb"]}) if stat else {}
    if "lightgbm" in names:
        out["lightgbm"] = M.forecast_lightgbm(history, tuning["lightgbm"])
    return out


def point_scores(actual: np.ndarray, forecast: np.ndarray, scales: X.Scales) -> dict:
    return {
        "wrmsse": X.wrmsse(actual, forecast, scales),
        "mae": X.mae(actual, forecast),
        "bias": X.bias(actual, forecast),
        "total": X.total_errors(actual, forecast),
    }


def by_class(
    actual: np.ndarray, forecast: np.ndarray, scales: X.Scales, classes: np.ndarray
) -> dict:
    out = {}
    for label in ("smooth", "erratic", "intermittent", "lumpy"):
        mask = classes == label
        sub = X.Scales(
            scales.squared[mask],
            scales.absolute[mask],
            scales.absolute_weekly[mask],
            scales.weights[mask],
        )
        out[label] = {
            "wrmsse": X.wrmsse(actual[mask], forecast[mask], sub),
            "weight": float(scales.weights[mask].sum()),
            "n_items": int(mask.sum()),
        }
    return out


def backtest(ctx: Context, tuning: dict, classes: pd.Series) -> dict:
    rows = []
    class_rows = []
    for origin in D.FOLD_ORIGINS:
        _log(f"backtest fold d_{origin}")
        fold = ctx.fold(origin)
        forecasts = fit_all(fold, tuning)
        np.savez_compressed(
            ctx.outputs / f"fold_{origin}.npz",
            actual=fold["actual"],
            items=np.asarray(fold["history"].items),
            **forecasts,
        )
        cls = classes.reindex(fold["history"].items).to_numpy()
        for name, fc in forecasts.items():
            rows.append(
                {
                    "origin": origin,
                    "model": name,
                    **point_scores(fold["actual"], fc, fold["scales"]),
                }
            )
            for label, res in by_class(fold["actual"], fc, fold["scales"], cls).items():
                class_rows.append({"origin": origin, "model": name, "class": label, **res})
    result = {"folds": rows, "by_class": class_rows}
    _write(ctx.outputs / "backtest.json", result)
    return result


# ---------------------------------------------------------------------------
# 3. Selection
# ---------------------------------------------------------------------------


def select(ctx: Context, backtest_result: dict) -> dict:
    table = pd.DataFrame(backtest_result["folds"]).pivot(
        index="origin", columns="model", values="wrmsse"
    )
    mean = table.mean()
    wins = (table.lt(table["seasonal_naive"], axis=0)).sum()
    eligible = [
        m for m in mean.index if m != "seasonal_naive" and wins[m] >= MIN_FOLDS_BEATING_BASELINE
    ]
    if not eligible:
        chosen = "seasonal_naive"
        reason = "no model beat seasonal naive in enough folds"
    else:
        best = min(eligible, key=lambda m: mean[m])
        close = [m for m in eligible if mean[m] <= mean[best] * (1 + TIE_TOLERANCE)]
        chosen = min(close, key=lambda m: M.COMPLEXITY[m])
        reason = (
            "lowest mean WRMSSE"
            if chosen == best
            else f"within {TIE_TOLERANCE:.0%} of {best} and simpler"
        )
    later = table.loc[list(D.FOLD_ORIGINS[2:])].mean()
    result = {
        "chosen": chosen,
        "reason": reason,
        "mean_wrmsse": mean.to_dict(),
        "mean_wrmsse_untuned_folds": later.to_dict(),
        "folds_beating_naive": wins.to_dict(),
        "ranking": mean.sort_values().index.tolist(),
    }
    _write(ctx.outputs / "selection.json", result)
    return result


# ---------------------------------------------------------------------------
# 4. Intervals and stocking on the backtest
# ---------------------------------------------------------------------------


def _interval_scores(actual_daily, quantiles, period, scales) -> dict:
    actual = actual_daily if period == "daily" else X.weekly(actual_daily)
    scale = scales.absolute if period == "daily" else scales.absolute_weekly
    return {
        "scaled_pinball": X.scaled_pinball(actual, quantiles, scale, scales.weights),
        "coverage": {str(t): X.coverage(actual, q) for t, q in quantiles.items()},
    }


def stocking_scores(actual_daily: np.ndarray, quantiles: dict, levels=SERVICE_LEVELS) -> dict:
    """Weekly stock at each service level, scored against weekly demand."""
    actual = X.weekly(actual_daily)
    out = {}
    for level in levels:
        stock = quantiles[level]
        short = np.clip(actual - stock, 0, None)
        surplus = np.clip(stock - actual, 0, None)
        out[str(level)] = {
            "stockout_share": float(np.mean(actual > stock)),
            "units_short": float(short.sum()),
            "units_short_share": float(short.sum() / actual.sum()),
            "fill_rate": float(1 - short.sum() / actual.sum()),
            "surplus_units": float(surplus.sum()),
            "surplus_share": float(surplus.sum() / actual.sum()),
            "stock_units": float(stock.sum()),
            "demand_units": float(actual.sum()),
        }
    return out


def interval_backtest(ctx: Context, chosen: str) -> dict:
    folds = []
    for origin in D.FOLD_ORIGINS:
        fold = ctx.fold(origin)
        saved = np.load(ctx.outputs / f"fold_{origin}.npz", allow_pickle=True)
        folds.append(
            {
                "origin": origin,
                "actual": saved["actual"],
                "point": saved[chosen],
                "stats": fold["stats"],
                "scales": fold["scales"],
            }
        )
    rows = []
    for k, fold in enumerate(folds):
        others = folds[:k] + folds[k + 1 :]
        for period in ("daily", "weekly"):
            pool = I.ResidualPool.from_folds(others, period)
            methods = {
                "empirical": pool.quantiles(fold["point"], fold["stats"]),
                "negative_binomial": I.negative_binomial_quantiles(
                    fold["point"], fold["stats"], period
                ),
            }
            for method, q in methods.items():
                row = {"origin": fold["origin"], "period": period, "method": method}
                row.update(_interval_scores(fold["actual"], q, period, fold["scales"]))
                if period == "weekly":
                    row["stocking"] = stocking_scores(fold["actual"], q)
                rows.append(row)

    summary = {}
    for period in ("daily", "weekly"):
        for method in ("empirical", "negative_binomial"):
            sel = [r for r in rows if r["period"] == period and r["method"] == method]
            summary[f"{period}_{method}"] = {
                "scaled_pinball": float(np.mean([r["scaled_pinball"] for r in sel])),
                "coverage": {
                    t: float(np.mean([r["coverage"][t] for r in sel])) for t in sel[0]["coverage"]
                },
            }

    def acceptable(key):
        cov = summary[key]["coverage"]
        return all(abs(cov[str(t)] - t) <= COVERAGE_TOLERANCE for t in (0.8, 0.95))

    weekly_keys = ["weekly_empirical", "weekly_negative_binomial"]
    ranked = sorted(weekly_keys, key=lambda k: summary[k]["scaled_pinball"])
    ok = [k for k in ranked if acceptable(k)]
    method_key = ok[0] if ok else ranked[0]
    result = {
        "rows": rows,
        "summary": summary,
        "chosen_method": method_key.removeprefix("weekly_"),
        "calibrated": bool(ok),
        "acceptable": {k: acceptable(k) for k in summary},
    }
    _write(ctx.outputs / "intervals.json", result)
    return result


# ---------------------------------------------------------------------------
# 5. Test window
# ---------------------------------------------------------------------------


def _pool_folds(ctx: Context, chosen: str, origins) -> list[dict]:
    out = []
    for origin in origins:
        saved = np.load(ctx.outputs / f"fold_{origin}.npz", allow_pickle=True)
        out.append(
            {
                "actual": saved["actual"],
                "point": saved[chosen],
                "stats": ctx.fold(origin, unlock_test=True)["stats"],
            }
        )
    return out


def quantiles_for(method: str, pool_folds, point, stats_, period) -> dict:
    if method == "empirical":
        return I.ResidualPool.from_folds(pool_folds, period).quantiles(point, stats_)
    return I.negative_binomial_quantiles(point, stats_, period)


def test(ctx: Context, tuning: dict, selection: dict, interval_result: dict) -> dict:
    if not (ctx.outputs / "selection.json").exists():
        raise RuntimeError("Selection has not been written; the test window stays locked.")
    chosen = selection["chosen"]
    method = interval_result["chosen_method"]
    _log(f"test window: refit {chosen} and seasonal naive to d_{D.LAST_TRAIN_DAY}")
    fold = ctx.fold(D.LAST_TRAIN_DAY, unlock_test=True)
    names = tuple(dict.fromkeys(("seasonal_naive", chosen)))
    forecasts = fit_all(fold, tuning, names)
    np.savez_compressed(
        ctx.outputs / f"fold_{D.LAST_TRAIN_DAY}.npz",
        actual=fold["actual"],
        items=np.asarray(fold["history"].items),
        **forecasts,
    )
    pool = _pool_folds(ctx, chosen, D.FOLD_ORIGINS)
    result = {"chosen": chosen, "interval_method": method, "models": {}}
    for name, fc in forecasts.items():
        result["models"][name] = point_scores(fold["actual"], fc, fold["scales"])
    classes = pd.read_csv(ctx.outputs / "items.csv", index_col="item_id")["demand_class"]
    cls = classes.reindex(fold["history"].items).to_numpy()
    result["by_class"] = {
        name: by_class(fold["actual"], fc, fold["scales"], cls) for name, fc in forecasts.items()
    }
    point = forecasts[chosen]
    saved_q = {}
    for period in ("daily", "weekly"):
        q = quantiles_for(method, pool, point, fold["stats"], period)
        saved_q.update({f"{period}_q{round(t * 100)}": v for t, v in q.items()})
        result[f"intervals_{period}"] = _interval_scores(fold["actual"], q, period, fold["scales"])
        if period == "weekly":
            result["stocking"] = stocking_scores(fold["actual"], q)
    np.savez_compressed(ctx.outputs / f"fold_{D.LAST_TRAIN_DAY}_quantiles.npz", **saved_q)
    _write(ctx.outputs / "test.json", result)
    return result


# ---------------------------------------------------------------------------
# 6. Final forecast
# ---------------------------------------------------------------------------


def final(ctx: Context, tuning: dict, selection: dict, interval_result: dict) -> dict:
    chosen = selection["chosen"]
    method = interval_result["chosen_method"]
    _log(f"final: refit {chosen} on d_1..d_{D.N_DAYS}")
    fold = ctx.fold(D.N_DAYS, unlock_test=True)
    point = fit_all(fold, tuning, (chosen,))[chosen]
    pool = _pool_folds(ctx, chosen, (*D.FOLD_ORIGINS, D.LAST_TRAIN_DAY))
    daily_q = quantiles_for(method, pool, point, fold["stats"], "daily")
    weekly_q = quantiles_for(method, pool, point, fold["stats"], "weekly")
    np.savez_compressed(
        ctx.outputs / "final.npz",
        items=np.asarray(fold["history"].items),
        point=point,
        **{f"daily_q{round(t * 100)}": v for t, v in daily_q.items()},
        **{f"weekly_q{round(t * 100)}": v for t, v in weekly_q.items()},
    )
    return {"chosen": chosen, "interval_method": method}

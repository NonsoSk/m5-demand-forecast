"""Reproduce the forecast under review, then score it the way it would be used.

The document in review/forecast_under_review.md describes its method closely
enough to rebuild. This script rebuilds it (step 1), recomputes the figures it
reports, and then evaluates the same model as an actual 28-day forecast of the
test window, against the seasonal naive baseline and the chosen model (step 2).
It also scores the document's stocking rule (forecast plus 20%) on that window.

It runs after the main pipeline's test stage and reads its outputs. Results go to
outputs/review.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from forecast import data as D
from forecast import metrics as X
from forecast import pipeline as P

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
SEED = 42  # the document's own seed
SAFETY = 1.2


def features(sales: np.ndarray, history: D.History, n_days: int) -> pd.DataFrame:
    """The document's features: yesterday's sales, sales a week ago, the mean of
    the previous seven days, price, weekday, month and SNAP flag. Leading zeros
    before launch are kept, as in the document."""
    n_items = sales.shape[0]
    frame = pd.DataFrame(sales[:, :n_days].T)
    cal = history.calendar.set_index("d").loc[1:n_days]
    price = history.daily_price.to_numpy()[:, :n_days]
    out = pd.DataFrame(
        {
            "item_code": np.repeat(np.arange(n_items), n_days),
            "day": np.tile(np.arange(1, n_days + 1), n_items),
            "lag_1": frame.shift(1).to_numpy().T.ravel(),
            "lag_7": frame.shift(7).to_numpy().T.ravel(),
            "roll_7": frame.shift(1).rolling(7).mean().to_numpy().T.ravel(),
            "price": np.nan_to_num(price, nan=0.0).ravel(),
            "wday": np.tile(cal["wday"].to_numpy(), n_items),
            "month": np.tile(cal["month"].to_numpy(), n_items),
            "snap": np.tile(cal[D.STATE_SNAP].to_numpy(), n_items),
            "y": sales[:, :n_days].ravel(),
        }
    )
    return out


COLS = ["item_code", "lag_1", "lag_7", "roll_7", "price", "wday", "month", "snap"]
PARAMS = {
    "objective": "regression",
    "learning_rate": 0.1,
    "num_leaves": 31,
    "verbosity": -1,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
}
ROUNDS = 300


def summary(y: np.ndarray, pred: np.ndarray, day: np.ndarray) -> dict:
    """The document's measures: R squared over item-days, MAPE over item-days with
    sales, and "department accuracy", one minus the WAPE of daily totals."""
    nonzero = y > 0
    totals = pd.DataFrame({"day": day, "y": y, "pred": pred}).groupby("day").sum()
    wape = float(np.abs(totals["pred"] - totals["y"]).sum() / totals["y"].sum())
    return {
        "r2": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
        "mape_nonzero": float(np.mean(np.abs(pred[nonzero] - y[nonzero]) / y[nonzero])),
        "share_zero_rows": float(1 - nonzero.mean()),
        "department_wape": wape,
        "department_accuracy": 1 - wape,
        "bias": float((pred.sum() - y.sum()) / y.sum()),
    }


def fit(frame: pd.DataFrame) -> lgb.Booster:
    return lgb.train(PARAMS, lgb.Dataset(frame[COLS], label=frame["y"]), num_boost_round=ROUNDS)


def main() -> None:
    history = D.load_history(PROCESSED, D.LAST_TRAIN_DAY)
    sales = history.sales.to_numpy(dtype=float)
    frame = features(sales, history, D.LAST_TRAIN_DAY).dropna()

    # Step 1: the document's evaluation. Random 80/20 split of all item-days.
    rng = np.random.default_rng(SEED)
    is_test = rng.random(len(frame)) < 0.2
    model = fit(frame[~is_test])
    test_rows = frame[is_test]
    pred = model.predict(test_rows[COLS])
    random_split = summary(test_rows["y"].to_numpy(), pred, test_rows["day"].to_numpy())
    first_day = history.first_day.to_numpy()[frame["item_code"].to_numpy()]
    prelaunch_rows = int((frame["day"].to_numpy() < first_day).sum())

    # Step 2: the same model as it would be used. Fit on everything to d_1913 and
    # forecast d_1914..d_1941 recursively, feeding each prediction back as a lag.
    full = fit(frame)
    path = np.concatenate([sales, np.zeros((len(sales), D.HORIZON))], axis=1)
    cal = history.calendar.set_index("d")
    price = np.nan_to_num(history.daily_price.to_numpy(), nan=0.0)
    for step in range(D.HORIZON):
        day = D.LAST_TRAIN_DAY + step + 1  # 1-based
        idx = day - 1
        rows = pd.DataFrame(
            {
                "item_code": np.arange(len(sales)),
                "lag_1": path[:, idx - 1],
                "lag_7": path[:, idx - 7],
                "roll_7": path[:, idx - 7 : idx].mean(axis=1),
                "price": price[:, idx],
                "wday": cal.loc[day, "wday"],
                "month": cal.loc[day, "month"],
                "snap": cal.loc[day, D.STATE_SNAP],
            }
        )
        path[:, idx] = np.clip(full.predict(rows[COLS]), 0, None)
    reviewed = path[:, D.LAST_TRAIN_DAY :]

    fold = P.Context(PROCESSED, OUTPUTS).fold(D.LAST_TRAIN_DAY, unlock_test=True)
    actual = fold["actual"]
    saved = np.load(OUTPUTS / f"fold_{D.LAST_TRAIN_DAY}.npz", allow_pickle=True)
    test_json = json.loads((OUTPUTS / "test.json").read_text())
    chosen = test_json["chosen"]

    stock = np.ceil(SAFETY * X.weekly(reviewed))
    weekly_actual = X.weekly(actual)
    result = {
        "document": {
            **random_split,
            "n_rows": int(len(frame)),
            "n_test_rows": int(is_test.sum()),
            "prelaunch_rows_included": prelaunch_rows,
        },
        "as_used": {
            "wrmsse_reviewed": X.wrmsse(actual, reviewed, fold["scales"]),
            "wrmsse_seasonal_naive": X.wrmsse(actual, saved["seasonal_naive"], fold["scales"]),
            "wrmsse_chosen": X.wrmsse(actual, saved[chosen], fold["scales"]),
            "bias_reviewed": X.bias(actual, reviewed),
            "total_reviewed": X.total_errors(actual, reviewed),
            "document_measures": summary(
                actual.ravel(),
                reviewed.ravel(),
                np.tile(np.arange(D.HORIZON), len(actual)),
            ),
            "chosen_measures": summary(
                actual.ravel(),
                saved[chosen].ravel(),
                np.tile(np.arange(D.HORIZON), len(actual)),
            ),
            "chosen": chosen,
            "forecast_units": float(reviewed.sum()),
            "actual_units": float(actual.sum()),
        },
        "stocking_rule": {
            "stockout_share": float(np.mean(weekly_actual > stock)),
            "units_short": float(np.clip(weekly_actual - stock, 0, None).sum()),
            "surplus_units": float(np.clip(stock - weekly_actual, 0, None).sum()),
            "stock_units": float(stock.sum()),
            "by_class_stockout": {},
        },
    }
    classes = pd.read_csv(OUTPUTS / "items.csv", index_col="item_id")["demand_class"]
    cls = classes.reindex(history.items).to_numpy()
    for label in ("smooth", "erratic", "intermittent", "lumpy"):
        mask = cls == label
        result["stocking_rule"]["by_class_stockout"][label] = float(
            np.mean(weekly_actual[mask] > stock[mask])
        )
    P._write(OUTPUTS / "review.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

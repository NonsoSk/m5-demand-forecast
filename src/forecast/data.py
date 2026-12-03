"""Loading, slicing and validation of the M5 files.

The raw CSVs are read once by `build_slice`, which checks them and writes the
store-department slice to parquet. Everything downstream reads the slice through
`load_history`, which takes an explicit cut-off day and will not return sales from
the test window unless asked to in so many words.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STORE = "CA_3"
DEPT = "FOODS_3"
STATE_SNAP = "snap_CA"

N_DAYS = 1941  # d_1 .. d_1941 in the evaluation release
N_CALENDAR_DAYS = 1969  # calendar and prices run 28 days past the last sale
HORIZON = 28
LAST_TRAIN_DAY = 1913  # the test window is d_1914 .. d_1941
TEST_START = LAST_TRAIN_DAY + 1
FOLD_ORIGINS = (1773, 1801, 1829, 1857, 1885)

ARCHIVE_SHA256 = "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774"
FILE_SHA256 = {
    "calendar.csv": "568d0fe5f41790142379698732908e4e57432c1c6396f3f59fb880a9c2b54231",
    "sales_train_evaluation.csv": (
        "c21a519596680feb86f27a9e62f6c8b583f8be60c2c195f080ae8ca2990af2b7"
    ),
    "sell_prices.csv": "5c7cf045b1abbdc8d5007809c40b3682c5216075937f93e2cef01caddc4a30d9",
}

CALENDAR_COLUMNS = [
    "date",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]
SALES_ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
PRICE_COLUMNS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]

# Syntetos-Boylan cut-offs
ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49
LONG_ZERO_RUN = 28


class DataValidationError(ValueError):
    pass


class TestWindowLocked(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def day_columns(n: int = N_DAYS) -> list[str]:
    return [f"d_{i}" for i in range(1, n + 1)]


# ---------------------------------------------------------------------------
# Raw files to slice
# ---------------------------------------------------------------------------


def read_raw(raw_dir: Path, verify_checksum: bool = True) -> dict[str, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    if verify_checksum:
        for name, expected in FILE_SHA256.items():
            if sha256(raw_dir / name) != expected:
                raise DataValidationError(f"{name} does not match the recorded SHA-256.")

    calendar = pd.read_csv(raw_dir / "calendar.csv")
    if list(calendar.columns) != CALENDAR_COLUMNS:
        raise DataValidationError(f"Unexpected calendar columns: {list(calendar.columns)}")

    sales = pd.read_csv(raw_dir / "sales_train_evaluation.csv")
    if list(sales.columns) != SALES_ID_COLUMNS + day_columns():
        raise DataValidationError("Unexpected columns in sales_train_evaluation.csv.")

    prices = pd.read_csv(raw_dir / "sell_prices.csv")
    if list(prices.columns) != PRICE_COLUMNS:
        raise DataValidationError(f"Unexpected price columns: {list(prices.columns)}")
    return {"calendar": calendar, "sales": sales, "prices": prices}


def prepare_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Add the day index and check the calendar is one unbroken run of days.

    The mirror drops the `d` column of the original file, so the day index is
    recovered from row order and checked against the known first date.
    """
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    if len(cal) != N_CALENDAR_DAYS:
        raise DataValidationError(f"Calendar has {len(cal)} rows, expected {N_CALENDAR_DAYS}.")
    steps = cal["date"].diff().dropna().dt.days
    if not (steps == 1).all():
        raise DataValidationError("Calendar dates are not consecutive.")
    if cal["date"].iloc[0] != pd.Timestamp("2011-01-29"):
        raise DataValidationError("Calendar does not start on 2011-01-29 (d_1).")
    cal.insert(0, "d", np.arange(1, len(cal) + 1))
    return cal


def build_slice(raw_dir: Path, out_dir: Path, verify_checksum: bool = True) -> dict:
    """Check the raw files, cut the store-department slice and write it to parquet.

    Returns the store and department totals used to confirm the scope, computed
    on the training period only.
    """
    raw = read_raw(raw_dir, verify_checksum)
    calendar = prepare_calendar(raw["calendar"])
    sales = raw["sales"]

    values = sales[day_columns()].to_numpy()
    if np.isnan(values).any():
        raise DataValidationError("Missing values in sales.")
    if (values < 0).any() or (values != np.round(values)).any():
        raise DataValidationError("Sales contain negative or non-integer values.")
    if sales.duplicated(["item_id", "store_id"]).any():
        raise DataValidationError("Duplicate item-store rows in sales.")

    train_units = values[:, :LAST_TRAIN_DAY].sum(axis=1)
    by_store = pd.Series(train_units).groupby(sales["store_id"].to_numpy()).sum()
    by_dept = pd.Series(train_units).groupby(sales["dept_id"].to_numpy()).sum()
    scope = {
        "store_units_train": by_store.sort_values(ascending=False).astype(int).to_dict(),
        "dept_units_train": by_dept.sort_values(ascending=False).astype(int).to_dict(),
    }

    keep = (sales["store_id"] == STORE) & (sales["dept_id"] == DEPT)
    wide = sales.loc[keep, ["item_id"] + day_columns()].set_index("item_id").sort_index()
    wide.columns = np.arange(1, N_DAYS + 1)
    wide = wide.astype(np.int32)

    prices = raw["prices"]
    prices = prices[(prices["store_id"] == STORE) & prices["item_id"].isin(wide.index)]
    prices = prices[["item_id", "wm_yr_wk", "sell_price"]].reset_index(drop=True)
    if prices.duplicated(["item_id", "wm_yr_wk"]).any():
        raise DataValidationError("Duplicate item-week prices.")
    unknown_weeks = set(prices["wm_yr_wk"]) - set(calendar["wm_yr_wk"])
    if unknown_weeks:
        raise DataValidationError(f"Price weeks not in calendar: {sorted(unknown_weeks)[:5]}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sales_long = wide.copy()
    sales_long.columns = sales_long.columns.astype(str)
    sales_long.reset_index().to_parquet(out_dir / "sales.parquet", index=False)
    calendar.to_parquet(out_dir / "calendar.parquet", index=False)
    prices.to_parquet(out_dir / "prices.parquet", index=False)
    (out_dir / "scope.json").write_text(json.dumps(scope, indent=2) + "\n")
    return scope


# ---------------------------------------------------------------------------
# Slice to model inputs
# ---------------------------------------------------------------------------


@dataclass
class History:
    """Sales up to a cut-off day, with calendar and prices for the whole period.

    Calendar and prices are returned beyond the cut-off because both are known in
    advance: the calendar trivially, and prices because the retailer sets them.
    """

    cutoff: int
    sales: pd.DataFrame  # items x days 1..cutoff, int
    calendar: pd.DataFrame  # one row per day 1..1969
    daily_price: pd.DataFrame  # items x days 1..1969, NaN where no price
    first_day: pd.Series  # first day on sale per item (first priced week)

    @property
    def items(self) -> pd.Index:
        return self.sales.index


def _read_slice(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    processed_dir = Path(processed_dir)
    sales = pd.read_parquet(processed_dir / "sales.parquet").set_index("item_id")
    sales.columns = sales.columns.astype(int)
    calendar = pd.read_parquet(processed_dir / "calendar.parquet")
    prices = pd.read_parquet(processed_dir / "prices.parquet")
    return sales, calendar, prices


def daily_prices(prices: pd.DataFrame, calendar: pd.DataFrame, items: pd.Index) -> pd.DataFrame:
    weekly = prices.pivot(index="item_id", columns="wm_yr_wk", values="sell_price")
    weekly = weekly.reindex(index=items)
    week_of_day = calendar.set_index("d")["wm_yr_wk"]
    daily = weekly.reindex(columns=week_of_day.to_numpy())
    daily.columns = week_of_day.index
    return daily


def load_history(processed_dir: Path, cutoff: int, unlock_test: bool = False) -> History:
    """Sales from d_1 to `cutoff` inclusive.

    A cut-off inside or beyond the test window raises unless `unlock_test` is set,
    so no modelling code can read test-period sales by accident.
    """
    if cutoff > LAST_TRAIN_DAY and not unlock_test:
        raise TestWindowLocked(
            f"Cut-off d_{cutoff} reaches into the test window; pass unlock_test=True "
            "only after the model has been chosen."
        )
    if not 1 <= cutoff <= N_DAYS:
        raise ValueError(f"Cut-off must lie in 1..{N_DAYS}.")
    sales, calendar, prices = _read_slice(processed_dir)
    price = daily_prices(prices, calendar, sales.index)
    first_day = price.notna().idxmax(axis=1).astype(int)
    return History(
        cutoff=cutoff,
        sales=sales.loc[:, :cutoff].copy(),
        calendar=calendar,
        daily_price=price,
        first_day=first_day,
    )


def load_actuals(processed_dir: Path, start: int, end: int) -> pd.DataFrame:
    """Sales for days `start`..`end`, for scoring. Test-window days must be unlocked
    through `load_history` first; this function is only called by the scoring step."""
    sales, _, _ = _read_slice(processed_dir)
    return sales.loc[:, start:end].copy()


# ---------------------------------------------------------------------------
# Data checks
# ---------------------------------------------------------------------------


def zero_runs(series: np.ndarray) -> list[int]:
    """Lengths of runs of zeros strictly inside the series (after the first sale and
    before the last), which is where a stockout or delisting would show."""
    nonzero = np.flatnonzero(series)
    if len(nonzero) < 2:
        return []
    gaps = np.diff(nonzero) - 1
    return [int(g) for g in gaps if g > 0]


def classify_demand(series: np.ndarray) -> tuple[str, float, float]:
    """Syntetos-Boylan class from average inter-demand interval and squared CV of
    non-zero demand sizes."""
    nonzero = np.flatnonzero(series)
    if len(nonzero) < 2:
        return "insufficient", float("nan"), float("nan")
    adi = len(series) / len(nonzero)
    sizes = series[nonzero].astype(float)
    cv2 = float((sizes.std(ddof=0) / sizes.mean()) ** 2)
    if adi < ADI_CUTOFF:
        label = "smooth" if cv2 < CV2_CUTOFF else "erratic"
    else:
        label = "intermittent" if cv2 < CV2_CUTOFF else "lumpy"
    return label, float(adi), cv2


@dataclass(frozen=True)
class SliceReport:
    n_items: int
    n_days: int
    first_date: str
    last_date: str
    n_items_full_price_history: int
    n_items_late_start: int
    latest_first_day: int
    n_sales_before_first_price: int
    n_price_gaps: int
    n_items_long_zero_run: int
    n_long_zero_runs: int
    longest_zero_run: int
    median_zero_share: float
    share_zero_days: float
    demand_classes: dict

    def to_dict(self) -> dict:
        return asdict(self)


def check_slice(history: History) -> tuple[SliceReport, pd.DataFrame]:
    """Checks from section 4 of the plan, on the history passed in.

    Returns the report and a per-item table (first day on sale, zero share, demand
    class, ADI, CV², longest internal zero run).
    """
    sales = history.sales
    price = history.daily_price.loc[:, : history.cutoff]
    rows = []
    sales_before_price = 0
    price_gaps = 0
    for item, series in sales.iterrows():
        values = series.to_numpy()
        start = int(history.first_day[item])
        sales_before_price += int(values[: start - 1].sum())
        priced = price.loc[item].to_numpy()[start - 1 :]
        price_gaps += int(np.isnan(priced).sum())
        on_sale = values[start - 1 :]
        runs = zero_runs(on_sale)
        label, adi, cv2 = classify_demand(on_sale)
        rows.append(
            {
                "item_id": item,
                "first_day": start,
                "days_on_sale": len(on_sale),
                "mean_daily_units": float(on_sale.mean()),
                "zero_share": float((on_sale == 0).mean()),
                "longest_zero_run": max(runs, default=0),
                "n_long_zero_runs": sum(r >= LONG_ZERO_RUN for r in runs),
                "demand_class": label,
                "adi": adi,
                "cv2": cv2,
            }
        )
    items = pd.DataFrame(rows).set_index("item_id")

    on_sale_mask = (
        np.arange(1, history.cutoff + 1)[None, :] >= items["first_day"].to_numpy()[:, None]
    )
    zero_days = ((sales.to_numpy() == 0) & on_sale_mask).sum()

    report = SliceReport(
        n_items=len(sales),
        n_days=history.cutoff,
        first_date=str(history.calendar["date"].iloc[0].date()),
        last_date=str(history.calendar["date"].iloc[history.cutoff - 1].date()),
        n_items_full_price_history=int((items["first_day"] <= 7).sum()),
        n_items_late_start=int((items["first_day"] > 7).sum()),
        latest_first_day=int(items["first_day"].max()),
        n_sales_before_first_price=sales_before_price,
        n_price_gaps=price_gaps,
        n_items_long_zero_run=int((items["n_long_zero_runs"] > 0).sum()),
        n_long_zero_runs=int(items["n_long_zero_runs"].sum()),
        longest_zero_run=int(items["longest_zero_run"].max()),
        median_zero_share=float(items["zero_share"].median()),
        share_zero_days=float(zero_days / on_sale_mask.sum()),
        demand_classes=items["demand_class"].value_counts().to_dict(),
    )
    return report, items

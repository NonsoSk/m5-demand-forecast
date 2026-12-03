# Item-level demand forecast and weekly stock levels (M5, store CA_3)

A 28-day daily forecast of unit sales for the 823 items in department FOODS_3 at
Walmart store CA_3, and weekly stock levels derived from it, using the public M5
competition data. It also contains a review of a flawed forecast of the same data.

This is independent work on public data, not an operational forecast for any
retailer.

## Deliverables

| File | What it is |
|---|---|
| [`reports/methods_memo.pdf`](reports/methods_memo.pdf) | Methods memo: approach, results, stock levels, limits (5 pages) |
| [`deliverables/forecast_CA3_FOODS3.xlsx`](deliverables/forecast_CA3_FOODS3.xlsx) | Workbook: item forecasts, weekly stock with a service-level input, backtest, data dictionary |
| [`review/review_memo.pdf`](review/review_memo.pdf) | Review of [`review/forecast_under_review.md`](review/forecast_under_review.md) |
| [`docs/forecasting_plan.md`](docs/forecasting_plan.md) | Plan, committed before the data were downloaded |
| [`DECISIONS.md`](DECISIONS.md) | Choices made after the plan, and departures from it |

## Results

Chosen model: one LightGBM model across all items (Tweedie loss, lags of at least
28 days, so the whole horizon is forecast at once). It was chosen on five 28-day
backtest windows under a rule fixed in the plan.

| | Seasonal naive | LightGBM |
|---|---:|---:|
| WRMSSE, backtest mean (5 windows) | 1.046 | 0.789 |
| WRMSSE, held-out test window | 0.923 | 0.742 |
| Mean absolute error per item-day, test | 2.22 | 1.88 |
| Department total, absolute error (WAPE), test | 5.9% | 6.2% |
| Bias, test | −0.7% | +4.7% |

AutoETS was second (0.829 in the backtest), and better than LightGBM in one of the
five windows.

Weekly stock levels are negative binomial quantiles around the forecast. In the
test window:

| Service level | Item-weeks short | Units short | Stock / demand |
|---|---:|---:|---:|
| 90% | 9.6% | 3.7% | 1.57 |
| 95% | 5.7% | 2.6% | 1.79 |
| 98% | 3.1% | 1.9% | 2.06 |

Three caveats, explained in the memo:

- The gain is at item level. For the department total, LightGBM was no better than
  seasonal naive in the test window, and its bias has changed sign between windows.
- The quantiles are slightly thin in the tail: the 95% level was short in 7.0% of
  item-weeks over the backtest. The 98% level is the one that delivers about 5%.
- Stock levels cover each week on its own and ignore carry-over, lead times and
  pack sizes.

## Reproducing

Requires [uv](https://docs.astral.sh/uv/) and, for the PDFs,
[Tectonic](https://tectonic-typesetting.github.io/).

```bash
make data       # download the M5 archive (about 50 MB) and verify checksums
make forecast   # slice, tune, backtest, select, intervals, test, final forecast
make review     # rebuild and score the forecast under review
make reports    # figures, numbers, workbook and both PDFs
make test       # unit tests
```

The forecast stage takes about 10 minutes on a laptop, most of it LightGBM tuning.
Runs are deterministic (fixed seeds, deterministic LightGBM), and a clean rerun of
the whole pipeline reproduces every committed result.

No number in the memos is typed by hand. `scripts/build_reports.py` writes them
to `reports/generated/numbers.tex` from the JSON files in `outputs/`.

## How the test window is protected

`load_history` in `src/forecast/data.py` refuses any cut-off inside the test window
unless it is called with `unlock_test=True`, and the test stage refuses to run until
`outputs/selection.json` exists. The commit history shows the plan, then the data
checks, then the models and backtest, then the test results.

## Layout

```
docs/forecasting_plan.md      plan written before the data were seen
data/README.md                source, checksums, slice, data checks
src/forecast/
    data.py                   loading, slicing, checks, test-window lock
    models.py                 statistical models (statsforecast) and LightGBM
    metrics.py                WRMSSE, scaled pinball loss, coverage
    intervals.py              empirical and negative binomial quantiles
    pipeline.py               tuning, backtest, selection, test, final forecast
    plots.py, workbook.py     figures and the Excel workbook
scripts/                      download, run, review, build reports
outputs/                      results as JSON (arrays are not committed)
reports/                      methods memo and its figures and generated tables
review/                       forecast under review and the review memo
tests/                        unit tests, run in CI without the data
```

## Data

M5 forecasting competition data, provided by Walmart and released by the
competition organisers; see [`data/README.md`](data/README.md). The data are not
included in this repository.

## Licence

Code: MIT. The data remain subject to the terms of the original competition.

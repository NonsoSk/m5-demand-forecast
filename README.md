# Item-Level Demand Forecast and Weekly Stock Levels

I created this project to forecast daily sales for every item in a large grocery department, and to turn those forecasts into a weekly stock level a department manager could use. A most-likely sales figure is not enough for that decision: the manager needs to know how much stock covers demand most of the time, and what that cover costs.

**This is an independent analysis of public data.** I used the M5 forecasting competition data, released by Walmart through the University of Nicosia. The forecast is not used by any retailer, and the stock levels have not been tested in a real store.

## What I set out to understand

I focused on store CA_3 and department FOODS_3: 823 items in the busiest store and largest department in the data. Two-thirds of these items sell intermittently, and 36% of the days an item was on sale recorded no sales at all, which makes them hard to forecast and expensive to over-stock.

My main questions were which forecasting method is most accurate at item level over a 28-day horizon, whether it beats a simple "same day last week" rule by enough to matter, how much stock is needed to cover a week's demand 90%, 95% or 98% of the time, and how far those cover levels can be trusted. I wrote the [forecasting plan](docs/forecasting_plan.md) before downloading the data, fixing the scope, the candidate models, the accuracy measure and the rule for choosing a model.

## How I approached the work

I checked the data first: checksums, the calendar, price coverage and long runs of zero sales. Items introduced partway through the data are treated as not yet on sale before their first price, rather than as having zero demand. I then compared six methods on five consecutive 28-day windows before the final month, kept that final month aside, and scored the chosen model on it once.

| Tool | How I used it |
|---|---|
| Python (pandas, NumPy, SciPy) | Load, slice and check the data; compute accuracy and quantiles |
| statsforecast | Seasonal naive, moving average, Croston (SBA), TSB and AutoETS, fitted per item |
| LightGBM | One model across all items with a Tweedie loss and lags of at least 28 days, so the whole month is forecast at once |
| openpyxl | Build the planning workbook, with the service level as an input |
| LaTeX (Tectonic) and matplotlib | Methods memo, review memo and figures; every number is read from the results |
| uv, pytest, Git and GitHub Actions | Pin dependencies, test the code and keep the history of the work |

One important decision was to compute weekly stock levels directly from weekly demand. Adding up daily 95% quantiles gives far too much stock, so I compared two ways of producing weekly quantiles and kept the one whose coverage held up on the backtest.

## Main findings

| Question | Result | What I take from it |
|---|---|---|
| Which method was most accurate? | LightGBM: WRMSSE **0.789** across the five backtest windows, against **0.829** for AutoETS and **1.046** for seasonal naive | Best in four of five windows; AutoETS won the other, so the margin is real but not uniform |
| Did it hold up on the final month? | WRMSSE **0.742** against **0.923** for seasonal naive, a **20%** reduction in scaled error | The choice made on the backtest was confirmed on data the model never saw |
| Is it better for the department total? | No: daily total error **6.2%** against **5.9%** for seasonal naive, with a **+4.7%** over-forecast | Use it for item decisions; check department plans separately |
| Do the stock levels deliver what they say? | Stock at the 95% level was short in **7.0%** of item-weeks in the backtest and **5.7%** in the final month | Slightly thin in the tail. The 98% level is the one that delivers about 5% |
| What does cover cost? | At the 95% level, stock was **1.79** times the demand it had to cover | Each week is covered on its own; stock carried between weeks would reduce this |

![WRMSSE by backtest window for each model](reports/figures/fig_folds.png)

*Scaled error by backtest window. LightGBM was tuned on the two shaded windows only.*

I also found that the store is closed on Christmas Day: it sold 0 to 4 units on 25 December each year, against a typical 2,900 a day. That made the planned percentage error on the department total meaningless for one backtest window, so I replaced it with total absolute error over total units and recorded the change in the [decision log](DECISIONS.md).

## My recommendations

Use the LightGBM forecast for item-level ordering, with stock set from the 98% column of the workbook if the aim is to be short in about one week in twenty. Do not add up the item forecasts to plan the department total without a separate check, because the total was biased in different directions in different months. Review the coverage of the stock levels each week against actual sales before relying on them.

## Reviewing a flawed forecast

I wrote a forecast of the same data that makes common mistakes, built it exactly as described, and [reviewed it](review/review_memo.pdf). It evaluates a one-day-ahead model on a random sample of days, so its validation looks unbiased, but used as a real 28-day forecast it over-forecast by **13%**. Its "forecast plus 20%" stock rule left **25%** of item-weeks short for the fastest-selling items. The model itself was competitive; the problems were in how it was tested and used. The [review folder](review/README.md) explains how the document was built.

## How I checked the work

The final month is locked in code: the loader refuses any cut-off inside it unless explicitly unlocked, and the test stage will not run until the model choice has been written to disk. The commit history shows the plan, then the data checks, then the models and backtest, then the test. Every number in the memos is generated from the results files, the code has 33 unit tests, and a clean rerun of the whole pipeline reproduced every committed result.

## Open or reproduce the project

| Resource | Purpose |
|---|---|
| [Methods memo (PDF)](reports/methods_memo.pdf) | Approach, results, stock levels and limits |
| [Planning workbook](deliverables/forecast_CA3_FOODS3.xlsx) | Item forecasts, weekly stock with a service-level input, backtest results, data dictionary |
| [Review memo (PDF)](review/review_memo.pdf) | Critique of a flawed forecast of the same data |
| [Forecasting plan](docs/forecasting_plan.md) | Scope, models, measures and selection rule, written before the data were seen |
| [Decision log](DECISIONS.md) | Choices made after the plan, and why |
| [Data notes](data/README.md) | Source, checksums, slice and data checks |

The analysis needs [uv](https://docs.astral.sh/uv/); the PDFs also need [Tectonic](https://tectonic-typesetting.github.io/).

```sh
make data       # download the M5 archive (about 50 MB) and verify checksums
make forecast   # slice, tune, backtest, select, quantiles, test, final forecast
make review     # rebuild and score the forecast under review
make reports    # figures, numbers, workbook and both PDFs
make test       # unit tests
```

Run from the repository root. The forecast stage takes about ten minutes on a laptop, most of it LightGBM tuning. The data are not stored in the repository.

## Scope and limitations

The data record sales, not demand: a day when an item was out of stock shows as zero sales, which pulls every forecast down for items that stock out often. There are no costs, margins, lead times or pack sizes, so the service level is an assumption and the stock levels are demand-side targets for a single week rather than an ordering policy. Prices are weekly, so day-level promotions are not visible.

Reasonable next steps are to add stock carried between weeks, to use cost and margin data to choose the service level, and to monitor forecast coverage against actual sales over several months.

Code is released under the [MIT licence](LICENSE). The data remain subject to the terms of the original competition.

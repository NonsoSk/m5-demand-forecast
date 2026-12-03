# Data

## Source

The M5 forecasting competition data: daily unit sales of 3,049 Walmart products in
ten stores across California, Texas and Wisconsin, from 29 January 2011, with a
calendar of events and SNAP days and weekly sell prices. The competition was run by
the Makridakis Open Forecasting Center at the University of Nicosia; the data were
provided by Walmart.

- Organisers' repository: <https://github.com/Mcompetitions/M5-methods>, which links
  the official copy of the dataset.
- Copy used here: the mirror kept by Nixtla, the maintainers of `statsforecast`,
  at <https://github.com/Nixtla/m5-forecasts> (`datasets/m5.zip`). It is fetched by
  `scripts/download_data.py`, which checks the checksums below.

The data are not redistributed in this repository. Use is subject to the terms of
the original competition.

## Files used

| File | Rows | Content |
|---|---:|---|
| `sales_train_evaluation.csv` | 30,490 | Units sold per item and store, days `d_1` to `d_1941` |
| `calendar.csv` | 1,969 | One row per day to 19 June 2016, with events and SNAP flags |
| `sell_prices.csv` | 6,841,121 | Price per item, store and Walmart week |

The archive also contains the validation release, the M5 weights and the actuals
for the 28 days after `d_1941` (`sales_test_evaluation.csv`). None of these is used.

## Checksums (SHA-256)

| File | SHA-256 |
|---|---|
| `m5.zip` | `cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774` |
| `calendar.csv` | `568d0fe5f41790142379698732908e4e57432c1c6396f3f59fb880a9c2b54231` |
| `sales_train_evaluation.csv` | `c21a519596680feb86f27a9e62f6c8b583f8be60c2c195f080ae8ca2990af2b7` |
| `sell_prices.csv` | `5c7cf045b1abbdc8d5007809c40b3682c5216075937f93e2cef01caddc4a30d9` |

## Differences from the Kaggle copy

The mirror's files differ in layout from those distributed on Kaggle, though not in
content as far as the checks below can tell:

- `calendar.csv` has no `d` column. Day numbers are recovered from row order. The
  loader checks that the dates are consecutive and that the first is 2011-01-29,
  which is `d_1` in the original.
- `sales_train_evaluation.csv` has no `id` column. Rows are identified by
  `item_id` and `store_id`, which the loader checks are unique.

## Slice

`CA_3`, department `FOODS_3`: 823 items. Units sold in the training period
(`d_1` to `d_1913`) confirm the scope set in the plan before the data were seen:

| Store | Units | | Department | Units |
|---|---:|---|---|---:|
| CA_3 | 11,188,180 | | FOODS_3 | 32,372,076 |
| CA_1 | 7,698,216 | | HOUSEHOLD_1 | 11,500,526 |
| TX_2 | 7,214,384 | | FOODS_2 | 7,629,822 |

`CA_3`/`FOODS_3` is also the largest store-department pair (5,576,362 units).

The slice is written to `data/processed/` as parquet by the `slice` stage of
`scripts/run_forecast.py`.

## Checks

Run on the training period. Full output in `outputs/data_checks.json` and, per
item, `outputs/items.csv`.

| Check | Result |
|---|---|
| Sales values | 1,941 per item, all non-negative integers, no missing values |
| Calendar | 1,969 consecutive days, 2011-01-29 to 2016-06-19 |
| Items on sale from the first week | 342 |
| Items whose first price comes later | 481; the latest starts on `d_1842` |
| Sales recorded before an item's first price | 0 |
| Weeks with no price after an item's first price | 0 |
| Items with a run of 28+ zero days inside their history | 543 (1,492 runs; longest 1,255 days) |
| Share of on-sale item-days with zero sales | 36.0% |

The zero padding before an item's first price is therefore not demand, and the
models start each item's history at its first priced week.

The long zero runs are common and some are very long. A run of 1,255 days with a
price recorded throughout is unlikely to be lack of demand; delisting or a data
issue is more likely. The data cannot tell these apart from stockouts or genuinely
slow periods, so nothing is imputed (plan, section 4).

### Demand classes

Syntetos and Boylan's scheme on each item's on-sale history (ADI cut-off 1.32,
CV² cut-off 0.49):

| Class | Items |
|---|---:|
| Smooth | 162 |
| Erratic | 95 |
| Intermittent | 326 |
| Lumpy | 240 |

Two-thirds of the items are intermittent or lumpy, which is why Croston-type
methods are among the candidates.

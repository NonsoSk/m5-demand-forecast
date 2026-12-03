# Forecasting plan

Status: written before the data were downloaded. Later changes are recorded in
`DECISIONS.md`, not edited in here.

The M5 data are public and have been studied extensively, so this is not a blind
forecast. The plan still does its job: it fixes the scope, the models, the
evaluation and the selection rule before any accuracy figure is seen, and it keeps
the final test window untouched until one model has been chosen.

## 1. Decision to be supported

A grocery department manager sets stock levels for each item ahead of each week.
Too little stock loses sales; too much ties up shelf space and, for fresh lines,
spoils. The forecast is useful only if it says how much stock covers demand most
of the time, not just the most likely sale.

The deliverable therefore has two parts:

1. A daily unit forecast per item for the next 28 days, with prediction intervals.
2. A recommended stock level per item for each of the four weeks, at a stated
   service level, with the expected number of stockout weeks and the expected
   surplus.

## 2. Scope

- **Store and department:** `CA_3`, department `FOODS_3`. `CA_3` is the
  highest-volume store in the data and `FOODS_3` the largest department, so this
  is the slice where forecast quality matters most in units. This is checked on
  the training data once downloaded. If either is not the largest, the choice
  stands anyway and the discrepancy is recorded.
- **Unit:** item by day. Roughly 800 series.
- **Horizon:** 28 days, the M5 horizon.
- **Data:** the M5 "evaluation" release, days `d_1` to `d_1941`
  (29 January 2011 to 19 June 2016), with calendar and weekly sell prices.

## 3. Data splits

| Window | Days | Use |
|---|---|---|
| Training history | `d_1` to origin | Model fitting |
| Backtest folds | Five consecutive 28-day windows ending at `d_1913` | Model comparison and interval calibration |
| Test | `d_1914` to `d_1941` | Scored once, after the model is chosen |

Backtest origins are `d_1773`, `d_1801`, `d_1829`, `d_1857` and `d_1885`. Each
fold refits on all data up to its origin and forecasts the next 28 days. No
information from after an origin is used for that fold, including prices that
would not yet be known; M5 prices are weekly and set in advance, so known future
prices are allowed, as they would be for a retailer planning its own promotions.

The test window is not loaded into any modelling code until section 7 is
complete. The loader takes an explicit cut-off day and the test is a separate
call.

## 4. Data checks

1. Checksum of the downloaded archive.
2. Each item has exactly 1,941 daily values, all non-negative integers.
3. Calendar has one row per day with no gaps.
4. Prices: coverage by item and week. An item's history before its first
   recorded price is treated as "not yet on sale", not as zero demand, because
   M5 pads early history with zeros.
5. Long runs of zeros in the middle of an item's history, which may be
   stockouts or delisting rather than lack of demand. Counted and reported; not
   imputed, because the data cannot distinguish the causes.
6. Share of zero days per item, to classify series as smooth, erratic,
   intermittent or lumpy (Syntetos and Boylan's ADI and CV² scheme).

## 5. Models

All models produce a daily point forecast per item.

| Model | Role | Notes |
|---|---|---|
| Seasonal naive (last week, same weekday) | Baseline | Any model must beat this to be used |
| 28-day moving average | Simple benchmark | Flat forecast |
| Croston (SBA) | Intermittent-demand method | Bias-corrected Croston |
| TSB | Intermittent-demand method | Handles items going obsolete |
| AutoETS, weekly season | Classical method | Per item |
| LightGBM, global | Machine learning | One model over all items, Tweedie loss |

The LightGBM model is direct, not recursive: every feature is lagged by at least
28 days, so one model covers the whole horizon and no forecast feeds the next.
Features are restricted to lags and rolling statistics of sales, calendar
variables (weekday, month, events, SNAP days in California), price and price
relative to the item's recent price, and item identifiers. Hyperparameters are
tuned on the first two folds only and frozen for the rest.

No model is tuned on the test window.

## 6. Prediction intervals

Weekly stock levels need quantiles of weekly demand, which cannot be obtained by
adding daily quantiles. Two methods are compared on the backtest:

1. **Empirical scaled residuals.** The point forecast for the week, with
   quantiles from backtest errors on weekly totals, scaled by each item's demand
   level and pooled across items in the same volume band.
2. **Negative binomial.** Weekly demand treated as negative binomial with the
   point forecast as mean and dispersion estimated per item from its history.

Quantiles at 50%, 80%, 90%, 95% and 98%. The method with the lower scaled pinball
loss on the backtest is used, provided its empirical coverage of the 80% and 95%
intervals is within 3 percentage points of nominal. If neither meets that, the
better one is used and the miscalibration is reported.

## 7. Evaluation and model choice

**Point accuracy**

- Primary: WRMSSE at item level, as defined for M5. Each item's RMSE is scaled by
  the in-sample RMSE of one-day naive forecasts from its first sale onward, and
  items are weighted by their dollar sales over the last 28 days of training.
  Scaled errors make items of different volume comparable, and dollar weights make
  the score reflect what matters to the store.
- Secondary: MAE, and bias as mean error divided by mean actual, for each item and
  for the department total.
- Not used: MAPE. Most items have zero-sale days, where it is undefined.

**Interval accuracy**

- Scaled pinball loss averaged over the quantiles above.
- Empirical coverage of the 80% and 95% intervals, on daily and weekly totals.

**Selection rule**

The model with the lowest mean WRMSSE across the five folds is chosen, provided
it beats seasonal naive in at least four of the five folds. Ties within 1% go to
the simpler model. Fold-by-fold results are reported, not only the mean.

After the choice is fixed, the chosen model and the seasonal naive baseline are
refitted on all data to `d_1913` and scored once on the test window.

## 8. Stocking recommendation

For each item and week, the recommended stock level is the weekly demand quantile
at the target service level. The default target is 95%, a common cycle service
level for grocery; the workbook also shows 90% and 98%, because the right level
depends on margins and spoilage costs that the data do not contain.

On the backtest and the test window the recommendation is scored by:

- the share of item-weeks in which demand exceeded the stock level (should be
  close to 5% at a 95% target),
- units short, and
- surplus units at the end of each week.

This treats each week independently and ignores stock carried over, lead times
and pack sizes. It is a demand-side recommendation, not a full replenishment
policy, and the deliverable says so.

## 9. Deliverables

- **Workbook (`.xlsx`):** a summary sheet, item-level 28-day forecasts with
  intervals, weekly stock levels at three service levels, backtest accuracy by
  model and fold, and a data dictionary. Formulas where a reader would expect to
  change an input, values elsewhere.
- **Methods memo (PDF, about two pages):** the question, the approach, the
  results, and what the forecast should and should not be used for.
- **Review memo (PDF):** a critique of a flawed forecast of the same data.

## 10. What the data cannot support

- No inventory records, so stockouts cannot be separated from lack of demand.
  Forecasts are of sales, which understate demand when shelves are empty.
- No costs or margins, so the service level is an assumption.
- No lead times or order constraints.
- Prices are weekly, so day-level promotions are not visible.

## References

- Makridakis, S., Spiliotis, E. and Assimakopoulos, V. (2022). M5 accuracy
  competition: Results, findings, and conclusions. *International Journal of
  Forecasting*, 38(4), 1346-1364.
- Syntetos, A. A. and Boylan, J. E. (2005). The accuracy of intermittent demand
  estimates. *International Journal of Forecasting*, 21(2), 303-314.
- Teunter, R. H., Syntetos, A. A. and Babai, M. Z. (2011). Intermittent demand:
  Linking forecasting to inventory obsolescence. *European Journal of
  Operational Research*, 214(3), 606-615.
- Hyndman, R. J. and Athanasopoulos, G. (2021). *Forecasting: Principles and
  Practice*, 3rd edition. OTexts.

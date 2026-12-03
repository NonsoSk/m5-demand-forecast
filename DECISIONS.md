# Decisions

Choices made after the plan (`docs/forecasting_plan.md`) was written, in the order
they came up. Each says whether it departs from the plan or fills a gap in it.

## 1. Data from the Nixtla mirror

*Gap.* Kaggle needs an account, and the organisers' copy is on Google Drive, which
does not download reliably from a script. Nixtla's mirror is fetched by URL and
checked against recorded checksums. Its files drop the `d` column of the calendar
and the `id` column of the sales file; the loader recovers day numbers from row
order and checks the first date and the continuity of the calendar. See
`data/README.md`.

## 2. Scope confirmed on training data

*As planned.* CA_3 is the highest-volume store and FOODS_3 the largest
department in `d_1` to `d_1913`, and the pair is the largest store-department
combination. Nothing changed.

## 3. History starts at an item's first priced week

*As planned* (section 4). Sales before the first price are all zero (checked), and
481 items start late. Every model sees each item's history from its first priced
week.

## 4. Items with less than 56 days on sale are not modelled

*Gap.* Some items have too little history at an origin for any per-item model. They
get the mean of their on-sale history (zero if none), identically under every model.
This affected one item at each backtest origin, the item launched on `d_1842`, with at most 0.03% of the dollar weight, and none at the test or final origins.

## 5. TSB smoothing constants tuned like LightGBM's settings

*Gap.* The plan named only LightGBM's hyperparameters, but TSB cannot run without
its two smoothing constants. They were chosen on the first two folds, the same rule,
from a 4 x 4 grid. The best (alpha_d = 0.1, alpha_p = 0.3) sits at the edge of the
grid for alpha_p; the surface is shallow there (0.840 to 0.843) and TSB was not
close to being chosen, so the grid was not extended. Croston SBA uses statsforecast's
fixed smoothing constant of 0.1.

## 6. LightGBM settings

*Gap.* Grid: Tweedie variance power 1.1, 1.3, 1.5; 31 or 127 leaves; 200 to 1,600
rounds in steps of 200 at a learning rate of 0.03. Chosen: 1.5, 31 leaves, 800
rounds. Every setting from 600 rounds up scored between 0.785 and 0.789, so the
choice matters little and the edge position of the variance power is not a
concern. Training uses the last three years (1,092 days) before each origin, for
speed; items' identities enter as a categorical feature.

## 7. Total MAPE replaced by WAPE

*Departure.* The first backtest run reported MAPE of the daily department total
alongside the planned measures. It came out near 400% for the per-item statistical
models, because the store is closed on Christmas Day (0 to 4 units sold, against a
typical 2,900) and the first backtest window contains 25 December 2015. The
statistical models do not know this; LightGBM does, through the event calendar.
MAPE on a day with almost no sales is meaningless, so the total is scored by WAPE
(total absolute error over total units). The plan's measures (WRMSSE, MAE, bias)
were not affected, the selection did not change, and the rerun reproduced the
earlier WRMSSE values exactly.

## 8. "Intervals" are upper quantiles

*Clarification.* The plan speaks of coverage of the 80% and 95% intervals but lists
only quantiles from 50% to 98%. A stock level needs only the upper end, so coverage
is measured as the share of outcomes at or below the 80% and 95% quantiles, which
is how the calibration rule was applied.

## 9. Interval details

*Gap.* Quantiles are rounded up to whole units, since demand is a count. The demand
level used to scale errors and to form volume bands is the mean daily sales over the
last 112 on-sale days (floored at one unit a month); bands are quartiles of that
level. In the backtest, the error-based method for each window used errors from the
other four only. The negative binomial's dispersion is estimated by the method of
moments from the last 16 weeks (daily or weekly as appropriate), and taken as
Poisson where the history is not over-dispersed. For the test window, errors from all
five backtest windows were available; for the final forecast, the test window's too.
These only matter for the error-based method, which was not chosen.

## 10. Weeks are 7-day blocks from the forecast origin

*Gap.* Stock levels are for days 1 to 7, 8 to 14 and so on after the origin, not
Walmart's fiscal weeks, so that every week is a full week of the forecast.

## 11. Negative binomial chosen although thin in the tail

*As planned.* It met the plan's rule (80% and 95% coverage within 3 points:
79.9% and 93.0%) and had the lower quantile loss. Its 95% coverage is near the edge
of the tolerance, and the 98% quantile covered only 95.7%. The memo reports this and
points to the 98% column for a true 5% stockout rate, rather than adjusting the
quantiles after the test window was seen.

## 12. Example items picked by rule

*Gap.* The items in the example figure are the highest-volume item in the smooth,
intermittent and lumpy classes, chosen by that rule in code, not by looking at
forecasts.

## 13. Review document rebuilt, not invented

*Method.* The forecast under review was written to describe a common set of
mistakes, then built exactly as described (`scripts/reproduce_review.py`, seed 42),
and its reported figures were filled in from that run. Its outcomes in the test
window are therefore real outcomes of that method, which is what makes the review
checkable. It was run after the main test stage and does not feed into any choice
made here.

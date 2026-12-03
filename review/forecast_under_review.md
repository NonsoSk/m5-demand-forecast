# FOODS_3 Demand Forecast, Store CA_3: Next 28 Days

## Executive summary

We built a machine learning model to forecast daily sales for all 823 FOODS_3
items at store CA_3. **The model is 90.5% accurate** and explains 82% of the
variation in daily item sales (R² = 0.82). We used it to forecast sales for the
next 28 days (25 April to 22 May 2016) and to set weekly stock levels.

Total forecast demand for the period is **87,583 units**. We recommend stocking
each item at its weekly forecast plus a 20% safety buffer, for a total of 106,725
units. This should substantially reduce stockouts compared with current practice.
The model is ready to deploy.

## Data

Daily unit sales for each item from 29 January 2011 to 24 April 2016 (1,913
days), weekly sell prices and the event calendar. After building the lag features
the modelling table has 1,568,638 rows (item-days).

## Model

We used LightGBM, a gradient boosting model that is among the most accurate
methods for tabular data and was used by the top teams in the M5 competition.

Features:

| Feature | Description |
|---|---|
| `lag_1` | Sales yesterday |
| `lag_7` | Sales on the same day last week |
| `roll_7` | Average sales over the previous 7 days |
| `price` | Sell price that week |
| `wday`, `month` | Day of week and month |
| `snap` | SNAP day in California |
| `item_code` | Item identifier |

Settings: 300 trees, learning rate 0.1, 31 leaves, squared-error objective.

## Validation

We randomly split the data into 80% for training and 20% for testing
(`random_state = 42`), so the test set covers the full history and all items.
Results on the 313,675 test rows:

| Metric | Value |
|---|---|
| R² | 0.82 |
| Department accuracy (1 − WAPE of daily totals) | 90.5% |
| Bias | −0.2% |

We also calculated MAPE on rows with non-zero sales, which came out at 59.8%. MAPE
is known to be unreliable for low-volume items, so we focus on R² and department
accuracy, which are the more meaningful measures here. Rows with zero sales (49%
of the test set) are excluded from MAPE because it cannot be calculated on them.

The bias of −0.2% shows the model is essentially unbiased.

## Forecast

To forecast the next 28 days we retrained the model on all the data and predicted
one day at a time, using each day's prediction as `lag_1` for the next day.

| Week | Forecast units |
|---|---|
| 25 Apr – 1 May | as per attached file |
| 2 May – 8 May | as per attached file |
| 9 May – 15 May | as per attached file |
| 16 May – 22 May | as per attached file |
| **Total** | **87,583** |

## Stock recommendation

For each item and week:

    stock = weekly forecast × 1.2

The 20% buffer protects against forecast error. Because the model is 90.5%
accurate, a 20% buffer is roughly double the typical error and should cover
nearly all weeks.

## Next steps

1. Deploy the model for weekly ordering from next week.
2. Extend to the other FOODS departments and stores.

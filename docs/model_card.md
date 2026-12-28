# Model card

## Task

Direct multi-step forecasting of facility grid import (`mi_a`, kWh per 15 min).

| Horizon | Steps | Use | Features |
|---|---|---|---|
| `h1` | 4 (1 hour) | operations | 25: lags 4–672, rolling mean and std, trend, calendar |
| `d1` | 96 (24 hours) | planning | 21: lags 96–672, rolling stats shifted by 96, calendar |

Every value-based feature for window `t` uses data at `t − h` or earlier, which `tests/test_features_split.py` checks. One model per horizon forecasts every window up to `h` steps after the last observation, so `d1` gives a full 24-hour curve.

## Protocol

- **Split** (chronological): initial training 22 May – 31 August; validation September – October as **4 expanding-window folds** (walk-forward); test November – December.
- **Why walk-forward?** A single October validation month sits just after a +50% jump in load. Models fitted only up to September looked worse than they are, and copying last week looked better than it is. Four folds judge every model across the regime change.
- **Progressive families**: persistence → seasonal naive → linear regression (OLS / Huber) → random forest → XGBoost (squared / absolute error) → ensemble (the best learned model averaged with the reference baseline, weight 0.5 or 0.7). Tree models predict the *change* from the anchor lag (`ResidualRegressor`), because trees can't extrapolate a level shift.
- **Selection**: lowest mean validation MAE. The test set is scored once, after selection.
- **Gate**: the selected model must beat persistence on test. The new version also has to be at least as good as the current `production` version, scored on the same test set.

## Results

See the tables in the [README](../README.md#results), `reports/model_comparison_*.csv`, and the MLflow experiment `smart-energy-forecast`.

## Deployed models

| | `h1` | `d1` |
|---|---|---|
| Family | ensemble: random forest (residual on `lag_4`) + persistence | ensemble: random forest (residual on `lag_96`) + seasonal naive |
| Test MAE | 6.38 kWh / 15 min | 16.22 kWh / 15 min |
| vs persistence | −0.8% | −21% |
| 96-window latency | ≈ 40 ms | ≈ 40 ms |

## Why not an LSTM?

The design allows an LSTM "only if justified". It isn't justified here:
1. There are 20k training windows from about 7 months.
2. Linear regression, random forest and XGBoost land within 0.7 MAE of each other on test (15.1, 15.6 and 14.9 at d1), so extra model capacity isn't what's missing.
3. The remaining error comes from events missing in the data (shutdowns, schedule changes, no weather), not from patterns a deeper model could find.

An LSTM would add a GPU dependency and serving complexity for no measurable gain.

## Limitations and risks

- Holidays and shutdowns not seen in training: test MAE in weeks with a public holiday is about 3 kWh higher. Monitoring flags it (error +95% in 18–31 December) and recommends retraining.
- The 2-day meter gap in November produces poor forecasts right after it: lags point into the gap.
- The model forecasts the facility total only. It knows nothing about individual machines, and must not be used for equipment control.

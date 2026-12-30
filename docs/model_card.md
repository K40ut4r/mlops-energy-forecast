# Model card

## Task

Direct multi-step forecasting of facility grid import (`mi_a`, kWh per 15 min).

| Horizon | Steps | Use | Features |
|---|---|---|---|
| `h1` | 4 (1 hour) | operations | 25: lags 4–672, rolling mean and std, trend, calendar |
| `d1` | 96 (24 hours) | planning | 21: lags 96–672, rolling stats shifted by 96, calendar |

Every value-based feature for window `t` uses data at `t − h` or earlier, which `tests/test_features_split.py` checks.

**Forecast origin.** A curve made at origin `T` covers `T + 1 … T + H`. Each lead time `k` comes from the model with the smallest horizon that covers it: `h1` for `k ≤ 4`, `d1` for `4 < k ≤ 96`. Every model is called with the same history, cut at `T`, so no input is later than `T`. Without this routing, the first window of a 24-hour curve would read nothing newer than `T − 95` (the `d1` model's newest lag is 96 steps). `tests/test_serving.py` checks both on a hand-built series where each value equals its position.

## Protocol

- **Split** (chronological, one job per period): initial training 22 May – 31 August; **selection** 1 September – 17 October as 4 expanding-window folds (walk-forward); **promotion** 18 – 31 October; **test** November – December.
- **Why walk-forward?** A single October validation month sits just after a +50% jump in load. Models fitted only up to September looked worse than they are, and copying last week looked better than it is. Four folds judge every model across the regime change.
- **Progressive families**: persistence → seasonal naive → linear regression (OLS / Huber) → random forest → XGBoost (squared / absolute error) → ensemble (the best learned model averaged with the reference baseline, weight 0.5 or 0.7). Tree models predict the *change* from the anchor lag (`ResidualRegressor`), because trees can't extrapolate a level shift.
- **Selection**: lowest mean walk-forward MAE picks the hyperparameters of each family, then the family.
- **Promotion gates**, on the promotion window only. Each candidate is fitted on all data before 18 October and scored on 18–31 October:
  1. the selected model must beat persistence there, otherwise persistence is registered;
  2. it must be at least as good as the current `production` configuration. That configuration is rebuilt from the `config` tag stored on its registry version and refitted on the same data. The stored production model itself can't be used here: it was trained up to 31 October, so it has already seen the window.
- **Final model**: the chosen configuration refitted on everything up to 31 October, which is what gets registered and served.
- **Test**: every family is scored once on November–December, **for reporting only**. `tests/test_models.py` corrupts all test targets and checks that selection, registration and promotion stay identical, while the test metrics change.
- **Metrics**: MAE (decisions), RMSE, sMAPE, WAPE, R², and MASE scaled by the in-sample error of "same value `h` steps earlier" on each model's own training data.

## Results

See the tables in the [README](../README.md#results), `reports/model_comparison_*.csv`, and the MLflow experiment `smart-energy-forecast`.

## Deployed models

| | `h1` | `d1` |
|---|---|---|
| Family | ensemble: 0.7 × XGBoost (residual on `lag_4`) + 0.3 × persistence | ensemble: 0.5 × random forest (residual on `lag_96`) + 0.5 × seasonal naive |
| Promotion-window MAE | 5.96 (persistence 6.81) | 10.82 (persistence 21.64) |
| Test MAE (reported) | 6.40 kWh / 15 min | 16.04 kWh / 15 min |
| vs persistence on test | −0.6% | −22% |
| 96-window latency | ≈ 40 ms | ≈ 40 ms |

## Why not an LSTM?

The design allows an LSTM "only if justified". It isn't justified here:
1. There are 20k training windows from about 7 months.
2. Linear regression, random forest and XGBoost land within 0.2 MAE of each other on test (15.10, 15.13 and 15.28 at d1), so extra model capacity isn't what's missing.
3. The remaining error comes from events missing in the data (shutdowns, schedule changes, no weather), not from patterns a deeper model could find.

An LSTM would add a GPU dependency and serving complexity for no measurable gain.

## Limitations and risks

- On test, the single learned models do slightly better at d1 than the deployed ensemble (about 15.1 vs 16.0). The protocol chose the ensemble without seeing test, and that choice is kept: switching now would be selecting on test.
- Holidays and shutdowns not seen in training: test MAE in weeks with a public holiday is about 3 kWh higher. Monitoring flags it (error +91% in 18–31 December) and recommends retraining.
- The 2-day meter gap in November produces poor forecasts right after it: lags point into the gap.
- The model forecasts the facility total only. It knows nothing about individual machines, and must not be used for equipment control.

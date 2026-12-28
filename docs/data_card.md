# Data card (Phase 2)

## Source

- Flynn et al., *Data* 2026, 11(5), 101, doi:10.3390/data11050101. Dataset doi:10.5281/zenodo.19180972. Licence CC BY 4.0.
- Hugging Face mirror `renumics/industrial-asset-level-electrical-energy-dataset`, revision `244cc67a7632f74c429be016555493aba5b54978` (pinned in `params.yaml`; every file is SHA-256-checked).
- A manufacturing facility in Ireland with about 150 staff and continuous production. 43 meters, monitored from 2024-12-31 to 2025-12-31. Gold-layer 15-minute aggregates in a star schema:

| Table | Rows | Role |
|---|---:|---|
| `fact_energy_15m` | 12,076,111 | one row per asset × signal × 15-min window (`value_float`) |
| `dim_asset` | 43 | meter metadata, stream start and end |
| `dim_signal_info` | 12 | 3 signals (`energy_kwh_15m`, `demand_kw`, `avg_power_kw_15m`) × 4 phases (L1, L2, L3, ALL) |
| `dim_observation_window` | 1,554 | coverage profiles: `data_coverage_pct`, `reliable_coverage_pct`, `is_reliable_window` |
| `fact_data_quality_event` | 24 | documented instrumentation faults (reversed CT polarity, phase misalignment, tag and CT-ratio errors) |

## Target definition

| Candidate | Finding | Decision |
|---|---|---|
| `mi_a`, grid import | the supply meter, signed, never negative: the plant never exported | **target** |
| `mi_b`, PV generation | 289 kWh in total, 0.02% of grid import, almost zero from October | ignored: net import ≈ gross consumption |
| Sum of sub-meters | not a closed system: `sb_a` + `sb_b` cover about 32% of `mi_a` | rejected |

Target: `mi_a`, `energy_kwh_15m`, phase `ALL`, in kWh per 15-minute window. Multiply by 4 for average kW.

## Coverage and quality (`reports/data/clean_summary.json`)

- `mi_a` was commissioned on **22 May 2025**, so the series runs from 22 May to 31 December 2025: 21,449 windows.
- 21,161 usable windows (98.66%), 287 missing in 4 gaps (the longest is 191 windows, about 2 days, 6–8 November), 1 unreliable window, and no documented fault on `mi_a`.
- Missing windows are **not interpolated**. An invented value would leak into lags and inflate metrics. Models see NaN, which they impute or skip.
- Great Expectations suites: raw 10/10, clean 6/6, features 29/29 (h1) and 25/25 (d1).

## EDA (`reports/eda/`)

| Fact | Value | Consequence |
|---|---|---|
| Weekday mean | 270 kW | weekday and holiday features |
| Weekend mean | 139 kW (−49%) | seasonal naive must use last *week*, not yesterday |
| Weekday peak | 07:00 UTC | time-of-day features (sin/cos) |
| Autocorrelation | 0.97 at 15 min, 0.91 at 1 h, 0.55 at 1 day, 0.65 at 1 week | persistence is a strong 1-hour baseline |
| Monthly import | 130 MWh in June → 210 MWh in October and November | level shift: models must be validated across it |
| Christmas | 24–31 December at about 1,100 kWh/day, against 7,000–9,000 normally | out of distribution: reported separately |

Figures: `daily_import.png`, `profile_by_hour.png`, `autocorrelation.png`, `asset_coverage.png`, `target_distribution.png`.

## Versioning

- `dvc.yaml` stages: ingest → validate → clean → eda → features → train → monitor.
- Outputs are cached by DVC and pushed to the `localstore` remote (`../dvc-storage`). Small metrics and figures are tracked in git.
- `dvc metrics show` and `dvc metrics diff` compare runs; `dvc dag` draws the pipeline.

## Known limitations

- About 7 months of target history, so no yearly seasonality can be learned.
- No weather or production-schedule data in the dataset.
- The Christmas shutdown appears only in the test period.

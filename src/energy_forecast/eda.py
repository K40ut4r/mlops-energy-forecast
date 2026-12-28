"""Exploratory data analysis: the figures and numbers behind the target choice.

Writes ``reports/eda/*.png`` and ``reports/eda/eda_summary.json``. Run with
``energy-forecast eda`` or ``dvc repro eda``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energy_forecast.config import Params
from energy_forecast.data import load
from energy_forecast.pipeline import load_series, reports_dir
from energy_forecast.utils import get_logger, write_json

log = get_logger(__name__)


def profile_stats(series: pd.Series) -> dict[str, Any]:
    """Weekly and daily structure of the series (kWh per 15 min -> kW = x 4).

    Args:
        series: Cleaned regular series.

    Returns:
        Means by day type, the peak hour, autocorrelations and monthly totals.
    """
    kw = series * 4
    dow = pd.DatetimeIndex(kw.index).dayofweek
    weekday = kw[dow < 5]
    weekend = kw[dow >= 5]
    by_hour = weekday.groupby(pd.DatetimeIndex(weekday.index).hour).mean()
    monthly = series.resample("MS").sum(min_count=1).dropna()
    return {
        "mean_kw_weekday": round(float(weekday.mean()), 1),
        "mean_kw_weekend": round(float(weekend.mean()), 1),
        "weekend_vs_weekday": round(float(weekend.mean() / weekday.mean() - 1), 3),
        "weekday_peak_hour_utc": int(np.asarray(by_hour.index)[int(by_hour.to_numpy().argmax())]),
        "autocorrelation": {
            f"lag_{lag}": round(float(series.autocorr(lag)), 3) for lag in (1, 4, 96, 672)
        },
        "monthly_kwh": {f"{k:%Y-%m}": round(float(v), 0) for k, v in monthly.items()},
        "max_kwh_per_window": round(float(series.max()), 2),
    }


def run_eda(p: Params) -> dict[str, Any]:
    """Compute the EDA summary and draw the figures.

    Args:
        p: Parameters.

    Returns:
        The summary written to ``eda_summary.json``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = reports_dir(p, "eda")
    raw_dir = p.path(p.data.raw_dir)
    series = load_series(p)
    assets = load.load_assets(raw_dir)
    summary = profile_stats(series)

    # solar (mi_b) vs grid import: is net import a fair proxy for consumption?
    try:
        pv = load.load_target_raw(raw_dir, p.target.model_copy(update={"asset_id": "mi_b"}))
        summary["pv_share_of_grid_import"] = round(
            float(pv["value_float"].clip(lower=0).sum() / series.sum()), 5
        )
    except (KeyError, ValueError):
        summary["pv_share_of_grid_import"] = None
    summary["assets"] = int(len(assets))
    summary["target_stream_start"] = str(series.index.min())

    fig, ax = plt.subplots(figsize=(11, 3.5))
    daily = series.resample("D").sum(min_count=90)
    ax.plot(daily.index, daily.to_numpy(), color="#2a6f97")
    ax.set_ylabel("kWh per day")
    ax.set_title(f"Daily grid import ({p.target.asset_id}): weekly rhythm, autumn step, Christmas")
    fig.tight_layout()
    fig.savefig(out / "daily_import.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    kw = series * 4
    dow = pd.DatetimeIndex(kw.index).dayofweek
    for label, mask, color in (
        ("weekdays", dow < 5, "#2a6f97"),
        ("weekends", dow >= 5, "#e07a1f"),
    ):
        part = kw[mask]
        hourly = part.groupby(pd.DatetimeIndex(part.index).hour).mean()
        ax.plot(hourly.index, hourly.to_numpy(), label=label, color=color, lw=2)
    ax.set_xlabel("hour (UTC)")
    ax.set_ylabel("mean kW")
    ax.set_title("Load profile by hour")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "profile_by_hour.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    lags = np.arange(1, 96 * 14 + 1)
    acf = [series.autocorr(int(lag)) for lag in lags[::4]]
    ax.plot(lags[::4] / 96, acf, color="#2a6f97")
    ax.set_xlabel("lag (days)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Autocorrelation: daily and weekly cycles")
    fig.tight_layout()
    fig.savefig(out / "autocorrelation.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    a = assets.sort_values("stream_start_utc")
    ax.barh(
        a["asset_id"],
        (a["stream_end_utc"] - a["stream_start_utc"]).dt.days,
        left=a["stream_start_utc"],
        color=["#c44" if i in ("mi_a", "mi_b") else "#8d99a6" for i in a["asset_id"]],
    )
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=6)
    ax.set_title("Staged commissioning of the 43 meters (red: grid import and PV)")
    fig.tight_layout()
    fig.savefig(out / "asset_coverage.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(series.dropna(), bins=80, color="#2a6f97")
    ax.set_xlabel("kWh per 15-minute window")
    ax.set_title("Distribution of the target")
    fig.tight_layout()
    fig.savefig(out / "target_distribution.png", dpi=120)
    plt.close(fig)

    write_json(out / "eda_summary.json", summary)
    log.info("eda: %s", {k: summary[k] for k in ("mean_kw_weekday", "mean_kw_weekend")})
    return summary

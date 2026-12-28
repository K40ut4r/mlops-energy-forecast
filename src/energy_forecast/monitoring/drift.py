"""Data drift (Evidently), performance degradation and the retraining decision.

* **Reference**: the windows the production model was trained on (up to ``val_end``).
* **Current**: the most recent ``current_days`` days.
* **Data drift**: Evidently tests every value-based feature and the target with
  the Population Stability Index (PSI >= 0.2 means a significant shift, the usual
  credit-risk convention). The share of drifted columns is compared with
  ``drift_share_alert``. The default Wasserstein test flags every column of every
  month on 3,000-row windows, which carries no information.
* **Timeline**: each month is compared with the month before, to show *when* the
  plant changed (for example the September to October jump in load).
* **Performance**: the production model is scored on the current window and its
  MAE compared with the test MAE recorded at registration.
* **Decision**: retrain when either signal crosses its threshold. Airflow reads
  ``retrain_decision.json`` and branches on it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energy_forecast.config import Params
from energy_forecast.features.build import CALENDAR, feature_columns
from energy_forecast.models.metrics import mae
from energy_forecast.serving.forecaster import load_forecaster
from energy_forecast.utils import get_logger, write_json

log = get_logger(__name__)
_DRIFT = re.compile(
    r"ValueDrift\(column=(?P<col>[^,]+),method=(?P<method>[^,]+),threshold=(?P<thr>[^)]+)\)"
)


def drift_columns(h: int, p: Params) -> list[str]:
    """Value-based columns watched for drift (calendar columns cannot drift)."""
    return ["y", *[c for c in feature_columns(h, p.features) if c not in CALENDAR]]


def parse_evidently(snapshot_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract per-column drift verdicts from an Evidently 0.7 report.

    Args:
        snapshot_dict: ``Snapshot.dict()`` of a report with ``DataDriftPreset``.

    Returns:
        ``drift_share``, ``drifted_columns`` and per-column ``score``/``method``/``drifted``.
    """
    columns: dict[str, dict[str, Any]] = {}
    share = None
    for m in snapshot_dict["metrics"]:
        name = m["metric_name"]
        if name.startswith("DriftedColumnsCount"):
            share = float(m["value"]["share"])
        hit = _DRIFT.match(name)
        if hit:
            score, thr = float(m["value"]), float(hit["thr"])
            p_value = "p_value" in hit["method"]
            columns[hit["col"]] = {
                "method": hit["method"],
                "score": round(score, 6),
                "threshold": thr,
                "drifted": score < thr if p_value else score >= thr,
            }
    drifted = sorted(c for c, v in columns.items() if v["drifted"])
    if share is None:
        share = len(drifted) / len(columns) if columns else 0.0
    return {"drift_share": round(share, 4), "drifted_columns": drifted, "columns": columns}


DRIFT_METHOD, DRIFT_THRESHOLD = "psi", 0.2


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, html_path: Path | None = None
) -> dict[str, Any]:
    """Run Evidently's data drift preset.

    Args:
        reference: Reference rows (same columns as ``current``).
        current: Current rows.
        html_path: Optional path for the interactive HTML report.

    Returns:
        Parsed drift summary.
    """
    from evidently import Report
    from evidently.presets import DataDriftPreset

    preset = DataDriftPreset(method=DRIFT_METHOD, threshold=DRIFT_THRESHOLD)
    snap = Report([preset]).run(current, reference)
    if html_path is not None:
        snap.save_html(str(html_path))
    return parse_evidently(snap.dict())


def drift_timeline(table: pd.DataFrame, cols: list[str], min_rows: int = 96 * 7) -> pd.DataFrame:
    """Month-over-month drift share (each full month against the previous one).

    Args:
        table: Feature table with ``time``.
        cols: Columns to test.
        min_rows: Months with fewer rows (a partial first month) are skipped.

    Returns:
        One row per month with its drift share and mean target.
    """
    t = pd.to_datetime(table["time"])
    months = [(m, part) for m, part in table.groupby(t.dt.to_period("M")) if len(part) >= min_rows]
    rows = []
    for (prev_m, prev), (month, part) in zip(months[:-1], months[1:]):
        res = drift_report(prev[cols], part[cols])
        rows.append(
            {
                "month": str(month),
                "vs": str(prev_m),
                "drift_share": res["drift_share"],
                "mean_kwh": round(float(part["y"].mean()), 2),
                "rows": len(part),
            }
        )
    return pd.DataFrame(rows)


def retrain_decision(
    drift_share: float, recent_mae: float, reference_mae: float, p: Params
) -> dict[str, Any]:
    """Decide whether to retrain.

    Args:
        drift_share: Share of drifted columns.
        recent_mae: Production MAE on the current window.
        reference_mae: Production MAE on the test set at registration.
        p: Thresholds.

    Returns:
        ``retrain`` flag and the reasons.
    """
    degradation = recent_mae / reference_mae - 1 if reference_mae > 0 else 0.0
    reasons = []
    if drift_share >= p.monitoring.drift_share_alert:
        reasons.append(f"drift share {drift_share:.2f} >= {p.monitoring.drift_share_alert}")
    if degradation >= p.monitoring.mae_degradation_alert:
        reasons.append(
            f"MAE {recent_mae:.2f} is {degradation:+.0%} vs test {reference_mae:.2f} "
            f"(alert at +{p.monitoring.mae_degradation_alert:.0%})"
        )
    return {
        "retrain": bool(reasons),
        "reasons": reasons,
        "drift_share": round(drift_share, 4),
        "recent_mae": round(recent_mae, 4),
        "reference_mae": round(reference_mae, 4),
        "mae_degradation": round(degradation, 4),
    }


def _plot_timeline(timeline: pd.DataFrame, alert: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = ["#c44" if s >= alert else "#2a6f97" for s in timeline["drift_share"]]
    labels = [f"{m}\nvs {v}" for m, v in zip(timeline["month"], timeline["vs"])]
    ax.bar(labels, timeline["drift_share"], color=colors)
    ax.axhline(alert, color="#c44", ls="--", lw=1, label=f"alert {alert}")
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of drifted columns")
    ax.set_title("Month-over-month data drift (Evidently, PSI >= 0.2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_monitoring(p: Params, horizon: str = "d1") -> dict[str, Any]:
    """Drift report, monthly timeline, performance check and retraining decision.

    Args:
        p: Parameters.
        horizon: Model whose features and performance are monitored.

    Returns:
        The decision with the drift summary.
    """
    out = p.root / "reports" / "monitoring"
    out.mkdir(parents=True, exist_ok=True)
    h = p.horizons[horizon]
    table = pd.read_parquet(p.features_path(horizon))
    cols = drift_columns(h, p)
    t = pd.to_datetime(table["time"])
    reference = table.loc[t <= p.split.val_end, cols]
    current_mask = t > t.max() - pd.Timedelta(days=p.monitoring.current_days)
    current = table.loc[current_mask]

    drift = drift_report(reference, current[cols], out / "drift_report.html")
    timeline = drift_timeline(table, cols)
    timeline.to_csv(out / "drift_timeline.csv", index=False)
    _plot_timeline(timeline, p.monitoring.drift_share_alert, out / "drift_timeline.png")

    fc = load_forecaster(p, horizon, source="local")
    feats = current[fc.meta.get("feature_columns", feature_columns(h, p.features))]
    recent = mae(current["y"], np.clip(fc.model.predict(feats), 0, None))
    decision = retrain_decision(drift["drift_share"], recent, float(fc.meta["test_mae"]), p)
    decision.update(
        {
            "horizon": horizon,
            "model_version": fc.meta.get("version"),
            "current_window": [str(current["time"].min()), str(current["time"].max())],
            "drifted_columns": drift["drifted_columns"],
        }
    )
    write_json(out / "drift_summary.json", drift)
    write_json(out / "retrain_decision.json", decision)
    log.info("monitoring: retrain=%s %s", decision["retrain"], decision["reasons"])
    return decision

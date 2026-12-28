"""Progressive model comparison, MLflow tracking, registry promotion and export.

For each horizon:

1. Every configuration of every family is scored by **walk-forward validation**:
   expanding-window folds over September-October, each fitted on all data before
   the fold. One nested MLflow run per configuration logs the mean fold metrics.
2. Families run in the progressive order of the design: persistence, seasonal
   naive, linear regression, random forest, XGBoost, then an **ensemble** that
   averages the best learned model with the reference baseline.
3. The best configuration of each family is refitted on train + validation and
   scored once on **test**, with inference latency and model size.
4. The family with the lowest *validation* MAE is selected; choosing on test would
   turn the test set into a second validation set.
5. The selected model must beat persistence on test; otherwise persistence is
   registered instead, so a model worse than "same as before" is never deployed.
6. The registry gate decides whether the new version replaces ``production``.
"""

from __future__ import annotations

import io
import itertools
import logging
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from energy_forecast.config import Params
from energy_forecast.features.build import feature_columns
from energy_forecast.models import registry
from energy_forecast.models.estimators import BlendRegressor, make_estimator
from energy_forecast.models.metrics import mae, regression_report
from energy_forecast.models.split import chronological_split, walk_forward_folds
from energy_forecast.utils import get_logger, git_commit, sha256_file, write_json

log = get_logger(__name__)
# cloudpickle is chosen on purpose (see log_model below); keep its warning out of the logs
logging.getLogger("mlflow.sklearn").setLevel(logging.ERROR)

BASELINES = ["persistence", "seasonal_naive"]
LEARNED = ["linear_regression", "random_forest", "xgboost"]
ENSEMBLE_WEIGHTS = [0.5, 0.7]  # weight of the learned model; the rest goes to the baseline
Factory = Callable[[], Any]


def param_grid(p: Params, family: str) -> list[dict[str, Any]]:
    """Expand the grid of one family from ``params.yaml``.

    Returns:
        A list of configurations; ``[{}]`` for families without a grid.
    """
    spec = getattr(p.models, family, None) or {}
    grid = spec.get("grid", {}) if isinstance(spec, dict) else {}
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def reference_baseline(h: int) -> str:
    """Baseline that an ensemble is built around: last week for day-ahead, else persistence."""
    return "seasonal_naive" if h >= 96 else "persistence"


def model_size_bytes(model: Any) -> int:
    """Size of the pickled model, as it would be stored."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.tell()


def inference_ms(model: Any, X: pd.DataFrame, repeats: int = 20) -> dict[str, float]:
    """Median latency of one 96-row forecast (a day-ahead curve) and per row."""
    batch = X.iloc[:96]
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        model.predict(batch)
        times.append(time.perf_counter() - t)
    med = float(np.median(times)) * 1000
    return {"latency_ms_96": round(med, 3), "latency_ms_per_row": round(med / len(batch), 4)}


def walk_forward_score(
    factory: Factory, folds: list[tuple[pd.DataFrame, pd.DataFrame]], cols: list[str]
) -> dict[str, float]:
    """Mean validation metrics of one configuration over the walk-forward folds."""
    reports = []
    for f_tr, f_va in folds:
        est = factory().fit(f_tr[cols], f_tr["y"])
        reports.append(regression_report(f_va["y"], est.predict(f_va[cols])))
    out = {k: float(np.mean([r[k] for r in reports])) for k in reports[0]}
    out["mae_worst_fold"] = max(r["mae"] for r in reports)
    return out


class _Run:
    """State shared by the family evaluations of one horizon."""

    def __init__(self, p: Params, name: str, h: int, df: pd.DataFrame, lineage: dict[str, Any]):
        self.p, self.name, self.h, self.lineage = p, name, h, lineage
        self.cols = feature_columns(h, p.features)
        self.train, self.val, self.test = chronological_split(
            df, p.split.train_end, p.split.val_end
        )
        self.dev = pd.concat([self.train, self.val])
        self.folds = walk_forward_folds(
            self.dev, p.split.train_end, p.split.val_end, p.split.n_folds
        )
        week = pd.to_datetime(self.test["time"]).dt.strftime("%G-%V")
        # weeks without a public holiday: the Christmas shutdown never occurs in training
        self.regular = (~week.isin(week[self.test["is_holiday"] == 1])).to_numpy()
        self.rows: dict[str, dict[str, Any]] = {}
        self.models: dict[str, Any] = {}
        self.preds: dict[str, np.ndarray] = {}
        self.uris: dict[str, str] = {}
        self.best_cfg: dict[str, dict[str, Any]] = {}

    def factory(self, family: str, cfg: dict[str, Any]) -> Factory:
        """Constructor of one configuration (ensembles are built from other families)."""
        rs = self.p.models.random_state
        if family == "ensemble":
            member, weight = cfg["member"], cfg["weight"]
            base = reference_baseline(self.h)
            return lambda: BlendRegressor(
                [
                    make_estimator(member, self.h, self.best_cfg[member], rs),
                    make_estimator(base, self.h, {}, rs),
                ],
                [weight, 1 - weight],
            )
        return lambda: make_estimator(family, self.h, cfg, rs)

    def evaluate(self, family: str, configs: list[dict[str, Any]]) -> None:
        """Tune one family on the folds, refit the best on dev and score it on test."""
        with mlflow.start_run(run_name=f"{self.name}-{family}", nested=True):
            mlflow.set_tags({**self.lineage, "family": family})
            best: tuple[dict[str, float], dict[str, Any]] | None = None
            for cfg in configs:
                with mlflow.start_run(run_name=f"{family}-trial", nested=True):
                    val_m = walk_forward_score(self.factory(family, cfg), self.folds, self.cols)
                    mlflow.set_tags({"family": family, "trial": "true", "horizon": self.name})
                    mlflow.log_params(cfg or {"baseline": family})
                    mlflow.log_metrics({f"val_{k}": v for k, v in val_m.items()})
                if best is None or val_m["mae"] < best[0]["mae"]:
                    best = (val_m, cfg)
            assert best is not None
            val_m, cfg = best
            self.best_cfg[family] = cfg
            est = self.factory(family, cfg)().fit(self.dev[self.cols], self.dev["y"])
            pred = np.clip(est.predict(self.test[self.cols]), 0, None)
            test_m: dict[str, float] = regression_report(self.test["y"], pred)
            test_m["mae_regular_weeks"] = round(
                mae(self.test["y"].to_numpy()[self.regular], pred[self.regular]), 4
            )
            perf = inference_ms(est, self.test[self.cols])
            size = model_size_bytes(est)
            mlflow.log_params(cfg or {"baseline": family})
            mlflow.log_metrics(
                {
                    "val_mae": val_m["mae"],
                    "val_mae_worst_fold": val_m["mae_worst_fold"],
                    **{f"test_{k}": v for k, v in test_m.items()},
                    **perf,
                    "model_size_bytes": size,
                }
            )
            info = mlflow.sklearn.log_model(
                est,
                name="model",
                signature=infer_signature(self.test[self.cols].head(50), pred[:50]),
                input_example=self.test[self.cols].head(3),
                # our own estimator classes; models are only loaded from our registry
                serialization_format="cloudpickle",
            )
        self.rows[family] = {
            "val_mae": round(val_m["mae"], 4),
            "val_mae_worst_fold": round(val_m["mae_worst_fold"], 4),
            **{f"test_{k}": v for k, v in test_m.items()},
            **perf,
            "size_kb": round(size / 1024, 1),
            "params": cfg,
        }
        self.models[family], self.preds[family], self.uris[family] = est, pred, info.model_uri
        log.info(
            "%s %-18s val MAE %.3f test MAE %.3f", self.name, family, val_m["mae"], test_m["mae"]
        )


def _plot(run: _Run, table: pd.DataFrame, chosen: str, out: Path) -> list[Path]:
    """Two report figures: a test fortnight and the test MAE of every family."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = run.test
    figs = []
    mask = (test["time"] >= "2025-11-10") & (test["time"] < "2025-11-24")
    week = test[mask] if mask.any() else test.iloc[: 96 * 14]
    pos = np.flatnonzero(test.index.isin(week.index))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(week["time"], week["y"], color="#222", lw=1.2, label="actual")
    for fam in dict.fromkeys(["persistence", reference_baseline(run.h), chosen]):
        ax.plot(week["time"], run.preds[fam][pos], lw=1, label=fam)
    ax.set_ylabel("kWh per 15 min")
    ax.set_title(f"{run.name}: test forecasts, 10-23 November 2025")
    ax.legend()
    fig.tight_layout()
    figs.append(out / f"{run.name}_forecast_vs_actual.png")
    fig.savefig(figs[-1], dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    t = table.sort_values("test_mae")
    colors = ["#c44" if f in BASELINES else "#2a6f97" for f in t.index]
    ax.barh(t.index, t["test_mae"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("test MAE (kWh per 15 min); red = baseline")
    ax.set_title(f"{run.name}: model comparison")
    fig.tight_layout()
    figs.append(out / f"{run.name}_model_comparison.png")
    fig.savefig(figs[-1], dpi=120)
    plt.close(fig)
    return figs


def train_horizon(p: Params, name: str, h: int) -> dict[str, Any]:
    """Run the comparison, registration and promotion of one horizon.

    Args:
        p: Parameters.
        name: Horizon name, e.g. ``d1``.
        h: Steps ahead.

    Returns:
        Summary with the comparison table, the selected family and the registry decision.
    """
    feat_path = p.features_path(name)
    df = pd.read_parquet(feat_path)
    lineage = {
        "git_commit": git_commit(p.root),
        "features_sha256": sha256_file(feat_path),
        "raw_fact_sha256": p.data.files.get("fact/fact_energy_15m.parquet", ""),
        "data_revision": p.data.revision,
        "horizon": name,
        "horizon_steps": h,
        "train_end": str(p.split.train_end),
        "val_end": str(p.split.val_end),
    }
    with mlflow.start_run(run_name=f"train-{name}") as parent:
        run = _Run(p, name, h, df, lineage)
        mlflow.set_tags({**lineage, "test_end": str(run.test["time"].max())})
        mlflow.log_params(
            {
                "horizon_steps": h,
                "n_features": len(run.cols),
                "n_folds": len(run.folds),
                "rows_dev": len(run.dev),
                "rows_test": len(run.test),
            }
        )
        for family in [*BASELINES, *LEARNED]:
            run.evaluate(family, param_grid(p, family))
        best_learned = min(LEARNED, key=lambda f: run.rows[f]["val_mae"])
        run.evaluate("ensemble", [{"member": best_learned, "weight": w} for w in ENSEMBLE_WEIGHTS])

        table = pd.DataFrame(run.rows).T.sort_values("val_mae")
        selected = str(table.index[0])
        test_mae = {str(k): float(v) for k, v in table["test_mae"].items()}
        beats = selected == "persistence" or test_mae[selected] < test_mae["persistence"]
        chosen, reason = selected, "lowest walk-forward validation MAE"
        if p.registry.require_beats_baseline and not beats:
            chosen = "persistence"
            reason = (
                f"{selected} had the lowest validation MAE but did not beat persistence on test"
            )
        decision = _register_and_promote(p, run, chosen)
        decision.update(
            {
                "selected_by_validation": selected,
                "registered": chosen,
                "reason": reason,
                "ensemble_member": best_learned,
            }
        )

        out = p.root / "reports" / "figures"
        out.mkdir(parents=True, exist_ok=True)
        for fig in _plot(run, table, chosen, out):
            mlflow.log_artifact(str(fig), "figures")
        csv = p.root / "reports" / f"model_comparison_{name}.csv"
        table.drop(columns="params").to_csv(csv)
        mlflow.log_artifact(str(csv))
        mlflow.set_tags({"selected_family": selected, "registered_family": chosen})
        mlflow.log_metrics({"registered_test_mae": test_mae[chosen]})

    summary = {
        "horizon": name,
        "steps": h,
        "rows": {"train": len(run.train), "val": len(run.val), "test": len(run.test)},
        "comparison": table.to_dict(orient="index"),
        "decision": decision,
        "parent_run_id": parent.info.run_id,
    }
    write_json(p.root / "reports" / "metrics" / f"{name}.json", _metrics_view(summary))
    return summary


def _metrics_view(summary: dict[str, Any]) -> dict[str, Any]:
    """Flat metrics file for ``dvc metrics show``."""
    chosen = summary["decision"]["registered"]
    c = summary["comparison"]
    return {
        "registered": chosen,
        "production_version": summary["decision"]["production_version"],
        "promoted": summary["decision"]["promoted"],
        "test_mae": c[chosen]["test_mae"],
        "test_rmse": c[chosen]["test_rmse"],
        "test_smape": c[chosen]["test_smape"],
        "test_r2": c[chosen]["test_r2"],
        "test_mae_regular_weeks": c[chosen]["test_mae_regular_weeks"],
        "persistence_test_mae": c["persistence"]["test_mae"],
        "families": {k: {"val_mae": v["val_mae"], "test_mae": v["test_mae"]} for k, v in c.items()},
    }


def _register_and_promote(p: Params, run: _Run, family: str) -> dict[str, Any]:
    """Register the chosen model, run the promotion gate and export production."""
    reg_name = registry.model_name(p, run.name)
    model, test, cols = run.models[family], run.test, run.cols
    new_mae = mae(test["y"], np.clip(model.predict(test[cols]), 0, None))
    mv = registry.register(
        run.uris[family],
        reg_name,
        {
            "family": family,
            "test_mae": round(new_mae, 4),
            "run_id": mlflow.active_run().info.run_id,  # type: ignore[union-attr]
            "git_commit": run.lineage["git_commit"],
            "features_sha256": run.lineage["features_sha256"],
            "data_revision": p.data.revision,
        },
    )
    prod = registry.version_by_alias(reg_name, registry.PRODUCTION)
    prod_mae = None
    promoted = True
    if prod is not None and prod.version != mv.version:
        try:  # score the current production model on the *same* test set
            old = registry.load_version(reg_name, prod.version)
            prod_mae = mae(test["y"], np.clip(old.predict(test[cols]), 0, None))
            promoted = new_mae <= prod_mae * (1 - p.registry.min_improvement_vs_production)
        except Exception as exc:  # incompatible features: the old model cannot be scored
            log.warning("could not score production v%s (%s); promoting", prod.version, exc)
    if promoted:
        registry.promote(reg_name, mv.version)
    current = registry.version_by_alias(reg_name, registry.PRODUCTION)
    assert current is not None
    same = current.version == mv.version
    prod_model = model if same else registry.load_version(reg_name, current.version)
    tags = current.tags or {}
    meta = {
        "registered_model": reg_name,
        "version": current.version,
        "family": tags.get("family", family),
        "horizon": run.name,
        "steps": run.h,
        "feature_columns": cols,
        "test_mae": float(tags.get("test_mae", new_mae)),
        "trained_until": str(p.split.val_end),
        "data_revision": p.data.revision,
        "git_commit": tags.get("git_commit", ""),
        "run_id": tags.get("run_id", ""),
    }
    registry.export_local(prod_model, meta, p.model_dir(run.name))
    return {
        "registered_model": reg_name,
        "new_version": mv.version,
        "new_test_mae": round(new_mae, 4),
        "previous_production_version": prod.version if prod else None,
        "previous_production_test_mae": round(prod_mae, 4) if prod_mae is not None else None,
        "promoted": promoted,
        "production_version": current.version,
    }


def train_all(p: Params) -> dict[str, Any]:
    """Train every horizon in ``params.yaml``."""
    registry.setup_mlflow(p)
    return {name: train_horizon(p, name, h) for name, h in p.horizons.items()}

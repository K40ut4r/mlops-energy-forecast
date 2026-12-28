"""Command line entry point: ``energy-forecast <stage>`` (or ``python -m energy_forecast.cli``).

DVC stages and the Airflow DAG run these commands, so a stage behaves the same
whichever tool starts it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable

from energy_forecast import pipeline
from energy_forecast.config import Params, load_params

STAGES: dict[str, Callable[[Params], Any]] = {
    "ingest": pipeline.stage_ingest,
    "validate": pipeline.stage_validate_raw,
    "clean": pipeline.stage_clean,
    "eda": pipeline.stage_eda,
    "features": pipeline.stage_features,
    "train": pipeline.stage_train,
    "monitor": pipeline.stage_monitor,
}


def main(argv: list[str] | None = None) -> int:
    """Run one stage, or ``all`` of them in order."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    ap = argparse.ArgumentParser(prog="energy-forecast", description=__doc__)
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--params", default=None, help="params.yaml to use")
    args = ap.parse_args(argv)
    p = load_params(args.params)
    names = list(STAGES) if args.stage == "all" else [args.stage]
    for name in names:
        result = STAGES[name](p)
        if name in ("validate", "monitor"):
            print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

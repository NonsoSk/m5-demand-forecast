"""Run the forecast end to end, or one stage at a time.

    uv run python scripts/run_forecast.py              # all stages
    uv run python scripts/run_forecast.py backtest     # one stage, reusing earlier outputs

Stages: slice, tune, backtest, select, intervals, test, final.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forecast import data as D
from forecast import pipeline as P

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "m5"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
STAGES = ("slice", "tune", "backtest", "select", "intervals", "test", "final")


def read(name: str) -> dict:
    return json.loads((OUTPUTS / name).read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="*", default=list(STAGES), choices=STAGES)
    args = parser.parse_args()
    ctx = P.Context(PROCESSED, OUTPUTS)

    if "slice" in args.stages:
        scope = D.build_slice(RAW, PROCESSED)
        history = D.load_history(PROCESSED, D.LAST_TRAIN_DAY)
        report, items = D.check_slice(history)
        items.to_csv(OUTPUTS / "items.csv")
        P._write(OUTPUTS / "data_checks.json", {"scope": scope, "checks": report.to_dict()})
        P._log(f"slice: {report.n_items} items, classes {report.demand_classes}")

    if "tune" in args.stages:
        P.tune(ctx)
    if "backtest" in args.stages:
        classes = P.pd.read_csv(OUTPUTS / "items.csv", index_col="item_id")["demand_class"]
        P.backtest(ctx, read("tuning.json"), classes)
    if "select" in args.stages:
        sel = P.select(ctx, read("backtest.json"))
        P._log(f"selected {sel['chosen']} ({sel['reason']})")
    if "intervals" in args.stages:
        res = P.interval_backtest(ctx, read("selection.json")["chosen"])
        P._log(f"interval method: {res['chosen_method']} (calibrated: {res['calibrated']})")
    if "test" in args.stages:
        P.test(ctx, read("tuning.json"), read("selection.json"), read("intervals.json"))
    if "final" in args.stages:
        P.final(ctx, read("tuning.json"), read("selection.json"), read("intervals.json"))


if __name__ == "__main__":
    main()

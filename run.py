"""Rebuild the empirical results and figures from the included rate and spot series."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from carry import baselines, forecasts, rotation
from carry.market import ROOT, load_market, metrics, period_metrics


def run(output, run_placebo=True):
    output.mkdir(exist_ok=True, parents=True)
    market = load_market()
    risk = forecasts.forecast(market)
    risk.to_csv(output / "forecasts.csv", index_label="date")
    original = baselines.evaluate(market, risk)
    baseline_stats = period_metrics(original).reset_index()
    baseline_stats["family"] = baseline_stats.strategy.str.split(" · ").str[0]
    baseline_stats.to_csv(output / "baseline_metrics.csv", index=False)
    rules, live, choices = rotation.backtest(market, risk)
    np.testing.assert_allclose(
        rules[0], original["Fixed carry · 100%"], rtol=0, atol=1e-13
    )
    parameters = pd.DataFrame(rotation.RULES, columns=rotation.PARAMETERS)
    rotation_stats = (
        period_metrics(rules.iloc[:, 1:]).reset_index().join(parameters, on="strategy")
    )
    rotation_stats.to_csv(output / "rotation_metrics.csv", index=False)
    choices.to_csv(output / "annual_selections.csv", index=False)
    live.to_csv(output / "walk_forward_daily.csv")
    methods = ["winners", "all_nine", "carry", "prior_risk_carry", "matched_carry"]
    scores = metrics(live[methods])
    scores["trading_fee_bp_year"] = [live[m + "_fee"].mean() * 2520000 for m in methods]
    scores.to_csv(output / "walk_forward.csv", index_label="method")
    from carry.figures import figures

    figures(output, market, baseline_stats, rotation_stats, live)
    if run_placebo:
        from carry.placebo import compare

        best = (
            rotation_stats.query("period == '2012–2025'").nlargest(1, "sharpe").iloc[0]
        )
        compare(output, market, risk, best, rules[int(best.strategy)])
    print(scores.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument(
        "--skip-placebo",
        action="store_true",
        help="Skip the 5,000 random trading schedules.",
    )
    args = parser.parse_args()
    run(args.output, not args.skip_placebo)

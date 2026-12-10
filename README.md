# Momentum after volatility spikes in FX carry trades

DS 5005 final project by Varun Bhatnagar. Can a trading desk reduce the worst losses of a currency carry basket while preserving its average return after fees? This repository reconstructs the original carry basket, its volatility and momentum benchmarks, and a USD-funded rotation into recent currency winners.

## Reproduce the analysis

From the repository root, use Python 3.12 and run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python run.py
```

The command builds all results from the included FRED snapshots. It writes tables to `output/` and charts to `output/figures/`. No API key is needed. Use `--skip-placebo` to skip the 5,000 random schedules or `--output PATH` to choose a destination. From Jupyter, [analysis.ipynb](analysis.ipynb) runs the same pipeline and walks through the results. The CLI needs only the four packages in `requirements.txt`.

## Data and design

The sample has 3,500 common trading days from January 3, 2012 through December 31, 2025. Prices from 2010 onward supply the pre-sample history. The universe is AUD, CAD, CHF, EUR, GBP, JPY, NOK, NZD and SEK. USD is the reporting and overlay funding currency. The two seven-year windows split at January 2019, before the pandemic.

- **Monthly carry basket.** Rank currencies by the short-term rates available at the prior close. Buy the highest three and borrow the lowest three, with one-sixth of gross notional in each position. Normalize quotes to dollars per currency unit. Daily excess P&L combines the log spot move with local interest less USD interest. Monthly rate observations enter with a two-month lag.
- **Costs and measurement.** Charge 5 bp on each amount bought or sold and 10 bp per year on gross exposure, accrued over calendar days. Annualize excess return and sample variance using 252 sessions. Measure drawdown on one plus cumulative net P&L at fixed notional. Scaled carry applies its exposure multiplier to both sides and their costs, with no additional leverage spread.
- **Baselines.** Test 18 EWMA/GARCH one-day 95% expected-shortfall rules across daily, weekly and monthly reviews and 25, 50 and 75 bp limits. Compare two 63-session momentum rules reviewed daily, weekly, monthly or annually. The benchmark curve varies static exposure.
- **Post-spike rotation.** Test 72 combinations of a 10%, 20% or 30% relative increase in forecast GARCH volatility, a wait of 1, 3, 5, 10, 15 or 21 trading sessions, and a rotation of 10%, 25%, 50% or 100%. Rank currencies by completed USD excess returns during the wait. Split the rotation equally among the top three. A new qualifying spike restarts the clock. Positions reset at the monthly carry roll and a pending review can cross that roll.
- **Walk-forward evaluation.** At the start of each year from 2019 to 2025, select the highest prior net Sharpe among the 72 strategies and a no-rotation fallback. Compare buying the winners with buying all nine on identical dates. Charge turnover on the live positions, including when settings change. The retrospectively volatility-matched carry comparator uses realized test volatility. The separately reported prior-risk comparator uses only earlier data.
- **Timing placebo.** For the highest full-sample Sharpe rule, assign its review schedules to eligible non-spike dates in the same year. Preserve review counts, holding durations and month-end exits. Rank each schedule's own winners and charge its own turnover. This comparison conditions on full-sample rule selection.

## Main results

| 2019–2025 walk-forward, after fees | Annualized net excess return | Sharpe | Maximum drawdown |
| --- | ---: | ---: | ---: |
| Post-spike winners | 1.76% | 0.433 | 5.01% |
| All nine on the same dates | 1.09% | 0.296 | 6.01% |
| Original carry | 0.81% | 0.269 | 6.10% |

The rotation improved realized Sharpe and reduced maximum drawdown over these seven years. Its annualized volatility rose from 3.00% to 4.05%. Across the full sample the best fixed rule used a 30% trigger, a 10-day wait and 100% rotation. Its settings were identified retrospectively.

## Finding a result

| Output | Contents |
| --- | --- |
| `baseline_metrics.csv`, `rotation_metrics.csv` | Annualized net excess return (%), annualized variance (percentage points squared), Sharpe, and maximum drawdown (%) for the full sample and each subperiod |
| `forecasts.csv` | Daily pre-return EWMA and GARCH forecasts |
| `annual_selections.csv` | Rule chosen for each walk-forward year and its training cutoff |
| `walk_forward.csv`, `walk_forward_daily.csv` | Performance, actual trading fees and daily net returns |
| `placebo.csv` | Observed rule (row 0) and 5,000 matched random schedules |
| `interest_rates.csv`, `aud_jpy_unwind.csv` | Average daily available rates by period and the USD value of a yen-funded AUD position in July–August 2024. The single-pair illustration includes interest and excludes fees. |
| `figures/` | Return–variance frontiers, drawdown paths, interest rates and the AUD/JPY example |

The data mappings and accounting are in [market.py](carry/market.py). The other modules cover [forecasts](carry/forecasts.py), [baseline portfolios](carry/baselines.py), [rotation and annual selection](carry/rotation.py), [random trading dates](carry/placebo.py) and [figures](carry/figures.py). Each CSV under `data/fred/` is named for its FRED series ID. For example, JPY per USD is [DEXJPUS](https://fred.stlouisfed.org/series/DEXJPUS), and USD per AUD is [DEXUSAL](https://fred.stlouisfed.org/series/DEXUSAL). Individual series pages identify the original provider, units and usage terms. The extension builds on the [DS 5005 case-study assignment](https://github.com/tbrown122387/ds-5005-public/blob/main/case-studies/final-project/prompt.html).

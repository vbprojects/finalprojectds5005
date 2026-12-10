"""Post-spike positions and expanding-window selection with live turnover costs."""

from itertools import product

import numpy as np
import pandas as pd

from .market import long_short, pnl

RULES = [(10, 1, 0), *product((10, 20, 30), (1, 3, 5, 10, 15, 21), (10, 25, 50, 100))]
PARAMETERS = ["vol_spike_pct", "delay_days", "rotate_pct"]


def review_weights(market, forecasts):
    thresholds, waits, shares = np.asarray(RULES).T
    fractions = shares[:, None] / 100
    last_spike = np.full(len(RULES), -1)
    jumps = np.sqrt(forecasts.GARCH_var).pct_change().to_numpy()
    for i, k in enumerate(market.positions):
        roll = market.spot.index[k].month != market.spot.index[k - 1].month
        if roll:
            basket = long_short(market.rates.iloc[k - 1, :-1])
            targets = np.tile(basket, (len(RULES), 1))
            broad_targets = targets.copy()
        else:
            last_spike[jumps[i] >= thresholds / 100] = i
        # A pending clock survives a monthly reset. A later spike restarts the clock.
        due = (last_spike >= 0) & (i - last_spike == waits)
        for lag in np.unique(waits[due]):
            ranks = np.argsort(market.legs[k - lag : k].sum(axis=0), kind="stable")
            winner = np.zeros(9)
            winner[ranks[-3:]] = 1 / 3
            mask = due & (waits == lag)
            targets[mask] = winner
            broad_targets[mask] = 1 / 9
        winners = (1 - fractions) * basket + fractions * targets
        broad = (1 - fractions) * basket + fractions * broad_targets
        yield i, k, basket, winners, broad, due


def backtest(market, forecasts):
    history = np.empty((len(market.positions), len(RULES)))
    old = np.zeros((len(RULES), 9))
    live_names = ["winners", "all_nine", "carry", "prior_risk_carry"]
    live_old = np.zeros((len(live_names), 9))
    daily, choices = [], []
    for i, k, basket, winners, broad, due in review_weights(market, forecasts):
        date = market.dates[i]
        if date.year >= 2019:
            if market.dates[i - 1].year != date.year:
                sample = history[:i]
                sd = sample.std(axis=0, ddof=1)
                scores = np.sqrt(252) * sample.mean(axis=0) / sd
                selected = scores.argmax()
                scale = sd[selected] / sd[0]
                choices.append(
                    (
                        date.year,
                        market.dates[i - 1],
                        *RULES[selected],
                        scores[selected],
                        scale,
                    )
                )
            live = np.stack(
                (winners[selected], broad[selected], basket, scale * basket)
            )
            net, fees = pnl(live, live_old, market.legs[k], market.days[k])
            daily.append(
                (date, bool(due[selected] and RULES[selected][2]), *net, *fees)
            )
            live_old = live
        history[i], _ = pnl(winners, old, market.legs[k], market.days[k])
        old = winners
    net = pd.DataFrame(history, index=market.dates, columns=range(len(RULES)))
    live = pd.DataFrame(
        daily,
        columns=["date", "review", *live_names, *[s + "_fee" for s in live_names]],
    ).set_index("date")
    scale = live.winners.std() / live.carry.std()
    live["matched_carry"] = scale * live.carry
    live["matched_carry_fee"] = scale * live.carry_fee
    choices = pd.DataFrame(
        choices,
        columns=[
            "year",
            "training_end",
            *PARAMETERS,
            "training_sharpe",
            "prior_carry_scale",
        ],
    )
    return net, live, choices

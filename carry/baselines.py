"""Volatility targeting, scheduled momentum and the fixed carry exposure curve."""

from itertools import product

import numpy as np
import pandas as pd

from .market import long_short, pnl


def evaluate(market, forecasts):
    frequencies = ("daily", "weekly", "monthly")
    risk_rules = list(product(("EWMA", "GARCH"), frequencies, (25, 50, 75)))
    momentum = list(
        product(("Ranked momentum", "Carry momentum filter"), (*frequencies, "annual"))
    )
    names = [f"{model} · {freq} · {bp} bp" for model, freq, bp in risk_rules]
    names += [f"{model} · {freq}" for model, freq in momentum]
    trend = market.spot.pct_change(63).to_numpy()
    weights = np.zeros((len(names) + 1, 9))
    scales = np.ones(len(risk_rules))
    history = []
    for i, k in enumerate(market.positions):
        prior, today = market.spot.index[k - 1 : k + 1]
        month = today.month != prior.month
        review = {
            "daily": True,
            "weekly": month or today.to_period("W-FRI") != prior.to_period("W-FRI"),
            "monthly": month,
            "annual": today.year != prior.year,
        }
        previous = weights.copy()
        if month:
            basket = long_short(market.rates.iloc[k - 1, :-1])
            scales.fill(1)
        for j, (model, freq, budget) in enumerate(risk_rules):
            if review[freq]:
                scales[j] = min(
                    scales[j], budget / 10000 / forecasts[f"{model}_es"].iat[i]
                )
            weights[j] = scales[j] * basket
        for j, (model, freq) in enumerate(momentum, len(risk_rules)):
            if review[freq]:
                signal = trend[k - 1]
                weights[j] = (
                    long_short(signal)
                    if model == "Ranked momentum"
                    else basket * (basket * signal > 0)
                )
        weights[-1] = basket
        history.append(pnl(weights, previous, market.legs[k], market.days[k])[0])
    history = np.asarray(history)
    portfolios = pd.DataFrame(history[:, :-1], index=market.dates, columns=names)
    fixed = {
        f"Fixed carry · {pct}%": history[:, -1] * (pct / 100) for pct in range(101)
    }
    return pd.concat([portfolios, pd.DataFrame(fixed, index=market.dates)], axis=1)

"""EWMA and monthly walk-forward Gaussian GARCH fits for filtered historical ES."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from .market import long_short


def variance_path(returns, seed, params):
    """Conditional variances before each observation, plus the one-step forecast."""
    omega, alpha, beta = params
    updates = omega + alpha * returns**2
    filtered, _ = lfilter([1.0], [1.0, -beta], updates, zi=[beta * seed])
    return np.r_[seed, filtered]


def fit_garch(history, seed):
    # Normalizing improves the conditioning of the intercept in the likelihood.
    unit = np.mean(history**2)
    data = history / np.sqrt(unit)

    def loss(params):
        v = variance_path(data, seed / unit, params)[:-1]
        return (np.log(v) + data**2 / v).mean()

    constraint = {"type": "ineq", "fun": lambda p: 0.9999 - p[1] - p[2]}
    fits = [
        minimize(
            loss,
            initial,
            method="SLSQP",
            bounds=[(1e-9, None), (0, 0.9999), (0, 0.9999)],
            constraints=constraint,
            options={"ftol": 1e-10, "maxiter": 200},
        )
        for initial in ((0.05, 0.05, 0.9), (0.3, 0.15, 0.55), (0.95, 0.04, 0.01))
    ]
    valid = [f for f in fits if f.success and constraint["fun"](f.x) >= -1e-8]
    if not valid:
        raise RuntimeError([f.message for f in fits])
    omega, alpha, beta = min(valid, key=lambda f: f.fun).x
    return omega * unit, alpha, beta


def risk(history, seed, params):
    v = variance_path(history, seed, params)
    losses = np.sort(-history * np.sqrt(v[-1] / v[:-1]))[::-1]
    es = (losses[:12].sum() + 0.6 * losses[12]) / 12.6
    assert es > 0 and np.all(v > 0)
    return v[-1], es


def forecast(market):
    rows = []
    for k in market.positions:
        t = k - 1
        roll = market.spot.index[t].month != market.spot.index[k].month
        if roll:
            basket = long_short(market.rates.iloc[t, :-1])
        history = market.legs[t - 251 : t + 1] @ basket
        seed = np.var(market.legs[t - 314 : t - 251] @ basket)
        if roll:
            params = fit_garch(history, seed)
        ewma_var, ewma_es = risk(history, seed, (0, 0.06, 0.94))
        garch_var, garch_es = risk(history, seed, params)
        rows.append((ewma_var, ewma_es, garch_var, garch_es))
    return pd.DataFrame(
        rows,
        index=market.dates,
        columns=["EWMA_var", "EWMA_es", "GARCH_var", "GARCH_es"],
    )

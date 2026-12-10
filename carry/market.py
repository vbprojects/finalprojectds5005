"""Load pinned FRED observations and implement the lab's fixed-notional accounting."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURRENCIES = ("EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK")
SPOT = (
    "DEXUSEU",
    "DEXJPUS",
    "DEXUSUK",
    "DEXSZUS",
    "DEXCAUS",
    "DEXUSAL",
    "DEXUSNZ",
    "DEXSDUS",
    "DEXNOUS",
)
USD_PER_UNIT = {"EUR", "GBP", "AUD", "NZD"}
RATES = (
    "ECBDFR",
    "IRSTCI01JPM156N",
    "IRSTCI01GBM156N",
    "IR3TIB01CHM156N",
    "IRSTCI01CAM156N",
    "IRSTCI01AUM156N",
    "IR3TIB01NZM156N",
    "IR3TIB01SEM156N",
    "IRSTCI01NOM156N",
    "IRSTCI01USM156N",
)
TRADING_FEE = 0.0005
ANNUAL_HOLDING_COST = 0.001


def series(identifier):
    path = ROOT / "data" / "fred" / f"{identifier}.csv"
    return (
        pd.read_csv(path, index_col=0, parse_dates=True, na_values=".")
        .iloc[:, 0]
        .dropna()
    )


@dataclass
class Market:
    spot: pd.DataFrame
    rates: pd.DataFrame
    legs: np.ndarray
    days: np.ndarray
    positions: np.ndarray

    @property
    def dates(self):
        return self.spot.index[self.positions]


def load_market():
    quotes = {}
    for currency, identifier in zip(CURRENCIES, SPOT):
        raw = series(identifier)
        quotes[currency] = raw if currency in USD_PER_UNIT else 1 / raw
    spot = pd.DataFrame(quotes).dropna().loc["2010":"2025"]
    rates = pd.DataFrame(
        {
            c: series(s).resample("MS").mean()
            for c, s in zip((*CURRENCIES, "USD"), RATES)
        }
    )
    rates.index += pd.DateOffset(months=2)
    rates = rates.reindex(spot.index, method="ffill") / 100
    days = spot.index.to_series().diff().dt.days
    accrual = np.expm1(np.log1p(rates.shift()).mul(days / 365, axis=0))
    interest = accrual.to_numpy()
    legs = np.log(spot).diff().to_numpy() + interest[:, :-1] - interest[:, -1:]
    positions = np.flatnonzero(spot.index.year >= 2012)
    return Market(spot, rates, np.ascontiguousarray(legs), days.to_numpy(), positions)


def long_short(scores):
    order = np.argsort(scores, kind="stable")
    weights = np.zeros(len(order))
    weights[order[:3]], weights[order[-3:]] = -1 / 6, 1 / 6
    return weights


def pnl(weights, previous, returns, calendar_days):
    fees = TRADING_FEE * np.abs(weights - previous).sum(axis=-1)
    holding_cost = (
        ANNUAL_HOLDING_COST * np.abs(weights).sum(axis=-1) * calendar_days / 365
    )
    return weights @ returns - fees - holding_cost, fees


def metrics(returns):
    mean, sd = returns.mean(), returns.std()
    wealth = 1 + returns.cumsum()
    return pd.DataFrame(
        {
            "ret": mean * 25200,
            "var": sd**2 * 2520000,
            "sharpe": np.sqrt(252) * mean / sd.replace(0, np.nan),
            "dd": 100 * (1 - wealth / wealth.cummax().clip(lower=1)).max(),
        }
    )


def period_metrics(returns):
    periods = {
        "2012–2025": returns,
        "2012–2018": returns.loc[:"2018"],
        "2019–2025": returns.loc["2019":],
    }
    return pd.concat(
        {name: metrics(rows) for name, rows in periods.items()},
        names=["period", "strategy"],
    )

"""Calendar-matched placebo for the fixed rule selected by full-sample Sharpe."""

from functools import lru_cache

import numpy as np
import pandas as pd

from .market import TRADING_FEE, long_short, pnl


def assignments(eligible, rng, n_draws):
    """Sample injective assignments of templates to months, uniform over feasible schedules."""
    order = sorted(range(len(eligible)), key=lambda e: len(eligible[e]))

    @lru_cache(None)
    def count(step, used):
        if step == len(order):
            return 1
        return sum(
            len(opts) * count(step + 1, used | (1 << m))
            for m, opts in eligible[order[step]].items()
            if not used & (1 << m)
        )

    if count(0, 0) == 0:
        raise ValueError("No feasible year-matched schedules")
    used = np.zeros(n_draws, dtype=int)
    result = np.full((n_draws, 12), -1, dtype=int)
    for step, e in enumerate(order):
        old = used.copy()
        for mask in np.unique(old):
            ids = np.flatnonzero(old == mask)
            options = []
            counts = []
            for m, opts in eligible[e].items():
                if mask & (1 << m):
                    continue
                completions = count(step + 1, int(mask) | (1 << m))
                if completions:
                    options.extend((m, o) for o in opts)
                    counts.extend([completions] * len(opts))
            choices = rng.choice(
                len(options), size=len(ids), p=np.asarray(counts) / sum(counts)
            )
            m, o = np.array(options)[choices].T
            result[ids, m] = o
            used[ids] |= 1 << m
    return result


def monthly_path(market, days, starts, ends, lag, share):
    first_k = market.positions[days[0]]
    basket = long_short(market.rates.iloc[first_k - 1, :-1])
    weights = np.tile(basket, (len(days), 1))
    for start, end in zip(starts, ends):
        k = market.positions[start]
        ranks = np.argsort(market.legs[k - lag : k].sum(axis=0), kind="stable")
        target = np.zeros(9)
        target[ranks[-3:]] = 1 / 3
        weights[start - days[0] : end - days[0]] = (1 - share) * basket + share * target
    # The first day's opening fee depends on the prior assigned month's final holdings.
    net = np.empty(len(days))
    for j, k in enumerate(market.positions[days]):
        previous = weights[j - 1] if j else weights[0]
        net[j], _ = pnl(weights[j], previous, market.legs[k], market.days[k])
    return net, weights[0], weights[-1]


def compare(output, market, risk, best, observed, n_draws=5000):
    dates = market.dates
    month = dates.to_period("M")
    monthly_reset = np.r_[True, month[1:] != month[:-1]]
    lag, share = int(best.delay_days), best.rotate_pct / 100
    spikes = (
        np.sqrt(risk.GARCH_var).pct_change().to_numpy() >= best.vol_spike_pct / 100
    ) & ~monthly_reset
    entries = np.array(
        [
            i
            for i in range(lag, len(dates))
            if spikes[i - lag] and not spikes[i - lag + 1 : i + 1].any()
        ]
    )
    rng = np.random.default_rng(28104)
    previous = np.zeros((n_draws + 1, 9))
    total = np.zeros(n_draws + 1)
    squares = np.zeros_like(total)
    peak = np.ones_like(total)
    drawdown = np.zeros_like(total)
    for year in np.unique(dates.year):
        months = [
            np.flatnonzero((dates.year == year) & (dates.month == m))
            for m in range(1, 13)
        ]
        options = [[monthly_path(market, days, [], [], lag, share)] for days in months]
        eligible, actual = [], np.zeros(12, dtype=int)
        for source, days in enumerate(months):
            starts = np.intersect1d(days, entries)
            if not len(starts):
                continue
            ends = np.r_[starts[1:], days[-1] + 1]
            choices = {}
            for m, candidate in enumerate(months):
                shift = candidate[-1] + 1 - ends[-1]
                proposed = starts + shift
                if proposed[0] < max(lag, candidate[0]):
                    continue
                if (spikes[proposed - lag] | spikes[proposed]).any() or np.isin(
                    proposed, entries
                ).any():
                    continue
                choices[m] = [len(options[m])]
                options[m].append(
                    monthly_path(market, candidate, proposed, ends + shift, lag, share)
                )
            eligible.append(choices)
            actual[source] = len(options[source])
            options[source].append(monthly_path(market, days, starts, ends, lag, share))
        random_choices = assignments(eligible, rng, n_draws)
        picks = np.vstack([actual, np.maximum(0, random_choices)])
        for m, days in enumerate(months):
            net, first, last = map(np.stack, zip(*options[m]))
            selection = picks[:, m]
            path = net[selection]
            path[:, 0] -= TRADING_FEE * np.abs(first[selection] - previous).sum(axis=1)
            previous = last[selection]
            np.testing.assert_allclose(path[0], observed.iloc[days], atol=1e-13)
            for day in path.T:
                total += day
                squares += day**2
                peak = np.maximum(peak, 1 + total)
                drawdown = np.maximum(drawdown, 1 - (1 + total) / peak)
    mean = total / len(dates)
    variance = (squares - len(dates) * mean**2) / (len(dates) - 1)
    draws = pd.DataFrame(
        {
            "ret": mean * 25200,
            "vol": 100 * np.sqrt(252 * variance),
            "sharpe": np.sqrt(252) * mean / np.sqrt(variance),
            "dd": 100 * drawdown,
        }
    )
    draws.index.name = "draw"
    draws.to_csv(output / "placebo.csv")
    print(
        f"Timing check: {len(entries)} observed reviews; draw 0 is the actual schedule."
    )

"""Figures for the original basket, post-spike frontier, drawdowns and carry unwind."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def frontier(ax, baseline, groups):
    """Compare attainable rules with continuous fixed exposures and the efficient set."""
    xmax = max(rows["var"].max() for _, rows in groups) * 1.04
    xmax = max(xmax, baseline["var"] * 1.05)

    def carry(x):
        return baseline.ret * np.sqrt(x / baseline["var"])

    for left, right, style in [
        (0, baseline["var"], "-"),
        (baseline["var"], xmax, "--"),
    ]:
        x = np.linspace(left, right, 180)
        ax.plot(
            x,
            carry(x),
            style,
            color="black",
            label="Fixed carry" if left == 0 else "Leveraged carry",
        )
    for label, rows in groups:
        ax.scatter(rows["var"], rows.ret, s=19, alpha=0.72, label=label)
    candidates = (
        pd.concat([rows for _, rows in groups])
        .sort_values(["var", "ret"], ascending=[True, False])
        .drop_duplicates("var")
    )
    efficient = candidates[
        (candidates.ret > candidates.ret.cummax().shift(fill_value=-np.inf))
        & (candidates.ret > carry(candidates["var"]) + 1e-10)
    ]
    ax.scatter(
        efficient["var"],
        efficient.ret,
        s=55,
        facecolors="none",
        edgecolors="black",
        label="Efficient rule",
    )
    ax.plot(
        baseline["var"],
        baseline.ret,
        marker="D",
        mfc="white",
        mec="black",
        ls="",
        label="100% exposure",
    )
    ax.set_xlabel("Annualized variance (percentage points²)")
    ax.set_ylabel("Annualized net excess return (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.15)


def figures(output, market, baselines, rotation, live):
    out = output / "figures"
    out.mkdir(exist_ok=True)
    periods = ("2012–2025", "2012–2018", "2019–2025")
    for name, families in [
        ("volatility", ["EWMA", "GARCH"]),
        ("momentum", ["Ranked momentum", "Carry momentum filter"]),
        ("rotation", ["USD-funded rotation"]),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
        for period, ax in zip(periods, axes):
            window = baselines[baselines.period == period]
            benchmark = window[window.strategy == "Fixed carry · 100%"].iloc[0]
            groups = [
                (
                    f,
                    rotation[rotation.period == period]
                    if name == "rotation"
                    else window[window.family == f],
                )
                for f in families
            ]
            frontier(ax, benchmark, groups)
            ax.set_title(period)
        fig.tight_layout()
        fig.savefig(out / f"{name}_frontier.png", dpi=150)
        plt.close(fig)
    wealth = 1 + live[["carry", "all_nine", "winners"]].cumsum()
    ax = (100 * (wealth / wealth.cummax().clip(lower=1) - 1)).plot(figsize=(9, 4))
    ax.set_ylabel("Decline from prior peak (%)")
    ax.figure.tight_layout()
    ax.figure.savefig(out / "walk_forward_drawdown.png", dpi=150)
    plt.close(ax.figure)
    quotes = market.spot.loc["2024-07-01":"2024-08-30", ["AUD", "JPY"]]
    rates = market.rates.loc[quotes.index, quotes.columns]
    days = quotes.index.to_series().diff().dt.days.fillna(0)
    accrued = np.exp(np.log1p(rates.shift()).mul(days / 365, axis=0).fillna(0).cumsum())
    values = 100 * (quotes / quotes.iloc[0]) * accrued
    values["net_pnl"] = values.AUD - values.JPY
    values.to_csv(output / "aud_jpy_unwind.csv", index_label="date")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    values[["AUD", "JPY"]].rename(
        columns={"AUD": "AUD asset", "JPY": "JPY liability"}
    ).plot(ax=axes[0], ylabel="USD")
    values.net_pnl.plot(ax=axes[1], ylabel="Net P&L (USD)")
    fig.tight_layout()
    fig.savefig(out / "aud_jpy_unwind.png", dpi=150)
    plt.close(fig)
    rates = market.rates.loc[market.dates].iloc[:, :-1] * 100
    averages = pd.DataFrame(
        {"2012–2018": rates.loc[:"2018"].mean(), "2019–2025": rates.loc["2019":].mean()}
    )
    averages["change_pp"] = averages.iloc[:, 1] - averages.iloc[:, 0]
    averages.to_csv(output / "interest_rates.csv", index_label="currency")
    ax = averages.iloc[:, :2].plot.bar(
        figsize=(9, 4), ylabel="Average annualized rate (%)", rot=0
    )
    ax.axhline(0, color="black", lw=0.7)
    ax.figure.tight_layout()
    ax.figure.savefig(out / "interest_rates.png", dpi=150)
    plt.close(ax.figure)

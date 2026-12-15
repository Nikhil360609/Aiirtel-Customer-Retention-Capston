"""Part C, task 5: three chart functions that each return a matplotlib Figure.

The Agg backend is used and no file is ever saved: the charts are checked by assertions on their
properties (see tests/test_charts.py). Every title states the finding with its number.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, as bars."""
    closed = _closed(tickets)
    means = closed[closed["city"].isin(METRO)].groupby("city")["resolution_hours"].mean().reindex(METRO)
    slowest, fastest = means.idxmax(), means.idxmin()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(means.index, means.values, color="#1F4E79")
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylim(bottom=0)  # bars start at zero so their heights compare honestly
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s tickets take %.1f hours on average, %.1f more than %s"
                 % (slowest, means[slowest], means[slowest] - means[fastest], fastest))
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours over the closed tickets."""
    x = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(x, bins=30, color="#1F4E79", edgecolor="white")
    ax.axvline(x.median(), color="#C0392B", linestyle="--")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")
    ax.set_title("Median ticket takes %.1f hours, but the slowest 10%% take over %.0f hours"
                 % (x.median(), x.quantile(0.9)))
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of outputs/subscriber_features.csv."""
    corr = features.select_dtypes(include="number").corr()
    with_churn = corr["churned"].drop("churned")
    top = with_churn.abs().idxmax()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.values[i, j]
            if not np.isnan(value):
                ax.text(j, i, "%.2f" % value, ha="center", va="center", fontsize=6)
    ax.set_title("%s has the strongest link to churn (r = %.2f)" % (top, with_churn[top]))
    fig.colorbar(image, ax=ax, label="Correlation")  # added after the main axes, so fig.axes[0] is the heatmap
    fig.tight_layout()
    return fig

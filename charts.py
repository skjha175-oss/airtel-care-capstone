"""Part C, Task 5: three chart functions. Each returns a matplotlib Figure; nothing is ever saved to disk.

The title of every chart states the finding with its number (the tests check that it contains a digit).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities as bars (y axis starts at 0, no legend)."""
    d = _closed(tickets)
    means = d[d["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    slow, fast = means.idxmax(), means.idxmin()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(means.index, means.values, color="#4c78a8")
    ax.bar_label(bars, labels=["%.1f" % v for v in means.values], padding=3)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s tickets take %.1f h to resolve, %.1f h longer than %s" % (slow, means.max(), means.max() - means.min(), fast))
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution_hours (closed tickets)."""
    x = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(x, bins=30, color="#59a14f", edgecolor="white")
    ax.axvline(x.median(), color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")
    ax.set_title("Median ticket takes %.1f h but the slowest 10%% take over %.0f h" % (x.median(), x.quantile(0.9)))
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of outputs/subscriber_features.csv."""
    corr = features.select_dtypes("number").corr()
    others = corr["churned"].drop("churned")
    top = others.abs().idxmax()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, "%.2f" % corr.values[i, j], ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("%s has the strongest link to churn (r = %.2f)" % (top, others[top]))
    fig.tight_layout()
    return fig

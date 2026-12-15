"""Part C: statistical evidence on Part A's clean tickets and the agents file.

Closed tickets = rows of data/clean/tickets.csv with a non-empty resolution_hours (3,492 rows), in file order.
Every statistic below uses them unless a task says otherwise.

Run (after Part A):  python part_c_stats.py
Writes outputs/descriptives.csv, outliers.csv, outlier_cutoffs.csv, sampling.csv, clt.json, hypothesis_tests.csv,
hypothesis_details.csv, confidence_intervals.csv, error_rates.csv.
t statistics are computed from their formulas with NumPy; SciPy supplies p-values and the F and chi-square tests.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load():
    tickets = pd.read_csv("data/clean/tickets.csv", parse_dates=["created_at"])
    agents = pd.read_csv("data/agents.csv")
    closed = tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)
    return closed, agents


def write(df, name):
    df.to_csv("outputs/%s" % name, index=False, lineterminator="\n")


# ------------------------------------------------------------------ Task 1
def descriptives_and_outliers(closed):
    x = closed["resolution_hours"]
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    desc = {"n": len(x), "mean": x.mean(), "median": x.median(), "std_sample": x.std(ddof=1), "std_population": x.std(ddof=0),
            "skew": x.skew(), "q1": q1, "q3": q3}
    values = [int(v) if k == "n" else round(float(v), 4) for k, v in desc.items()]
    write(pd.DataFrame({"metric": list(desc), "value": pd.Series(values, dtype=object)}), "descriptives.csv")

    rows, cutoffs = [], []
    for k in (1.0, 1.5, 3.0):
        upper, lower = q3 + k * iqr, q1 - k * iqr
        assert (x < lower).sum() == 0, "the brief says no value falls below the lower fence"
        count = int((x > upper).sum())
        rows.append({"method": "iqr", "parameter": k, "count": count})
        cutoffs.append({"method": "iqr", "parameter": k, "cutoff_hours": round(float(upper), 2), "count": count,
                        "share_of_tickets_pct": round(100 * count / len(x), 2)})
    z = (x - x.mean()) / x.std(ddof=0)                       # population standard deviation
    count = int((z.abs() > 3).sum())
    rows.append({"method": "zscore", "parameter": 3.0, "count": count})
    cutoffs.append({"method": "zscore", "parameter": 3.0, "cutoff_hours": round(float(x.mean() + 3 * x.std(ddof=0)), 2),
                    "count": count, "share_of_tickets_pct": round(100 * count / len(x), 2)})
    write(pd.DataFrame(rows), "outliers.csv")
    write(pd.DataFrame(cutoffs), "outlier_cutoffs.csv")     # extra file: the hour value behind each rule (used in C-4)


# ------------------------------------------------------------------ Task 2
def tvd(sample, population):
    p = population["city"].value_counts(normalize=True)
    s = sample["city"].value_counts(normalize=True).reindex(p.index, fill_value=0.0)
    return 0.5 * float((s - p).abs().sum())


def sampling_and_clt(closed):
    pop_mean = closed["resolution_hours"].mean()
    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)
    rows = [{"method": name, "n": len(s), "mean_error": round(abs(float(s["resolution_hours"].mean()) - pop_mean), 4),
             "city_tvd": round(tvd(s, closed), 4)}
            for name, s in (("srs", srs), ("stratified", stratified), ("convenience", convenience))]
    write(pd.DataFrame(rows), "sampling.csv")

    values = closed["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    empirical = float(means.std(ddof=1))
    theoretical = float(values.std(ddof=0) / np.sqrt(50))
    clt = {"empirical_sd_of_means": round(empirical, 4), "theoretical_se": round(theoretical, 4),
           "ratio": round(empirical / theoretical, 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
           "skew_of_population": round(float(pd.Series(values).skew()), 4)}
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)


# ------------------------------------------------------------------ Task 3
def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def hypothesis_tests(closed, agents):
    x = closed["resolution_hours"].to_numpy()
    tests, details = [], []

    # T1 one-sample: H0 mean = 24
    n = len(x)
    t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
    p1 = 2 * stats.t.sf(abs(t1), n - 1)
    tests.append(("T1", "one-sample t: mean resolution hours = 24", t1, n - 1, p1))
    details.append(("T1", "sample_mean_hours", x.mean()))

    # T2 two-sample: weekday against weekend (Welch standard error, df = n1 + n2 - 2 by the brief's simplification)
    weekday = closed.loc[closed["created_at"].dt.dayofweek < 5, "resolution_hours"].to_numpy()
    weekend = closed.loc[closed["created_at"].dt.dayofweek >= 5, "resolution_hours"].to_numpy()
    n1, n2 = len(weekday), len(weekend)
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(weekday.var(ddof=1) / n1 + weekend.var(ddof=1) / n2)
    df2 = n1 + n2 - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)
    tests.append(("T2", "two-sample t: weekday mean = weekend mean", t2, df2, p2))
    details += [("T2", "mean_weekday_hours", weekday.mean()), ("T2", "mean_weekend_hours", weekend.mean()),
                ("T2", "n_weekday", n1), ("T2", "n_weekend", n2)]

    # T3 paired: hours_before - hours_after for the 30 agents
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = 2 * stats.t.sf(abs(t3), len(d) - 1)
    tests.append(("T3", "paired t: mean of hours_before - hours_after = 0", t3, len(d) - 1, p3))
    details.append(("T3", "mean_improvement_hours", d.mean()))

    # T4 one-way ANOVA across the four metro cities (F and p from SciPy)
    metro = closed[closed["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    f, p4 = stats.f_oneway(*groups)
    df_between = len(METROS) - 1
    tests.append(("T4", "one-way ANOVA: equal mean resolution hours in 4 metro cities", f, df_between, p4))
    details += [("T4", "mean_hours_" + c, g.mean()) for c, g in zip(METROS, groups)]
    details.append(("T4", "df_within_not_in_main_table", len(metro) - len(METROS)))

    # T5 chi-square test of independence: metro city against channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, expected = stats.chi2_contingency(table)
    tests.append(("T5", "chi-square: channel mix independent of metro city", chi2, dof, p5))
    for ch in table.columns:
        share = table[ch] / table.sum(axis=1)
        details.append(("T5", "share_%s_Hyderabad" % ch, share["Hyderabad"]))
        details.append(("T5", "share_%s_other_metros" % ch,
                        table.loc[table.index != "Hyderabad", ch].sum() / table.loc[table.index != "Hyderabad"].to_numpy().sum()))
    details.append(("T5", "min_expected_count", expected.min()))

    out = pd.DataFrame([{"test_id": i, "description": desc, "statistic": round(float(s), 4), "df": int(dfree),
                         "p_value": float(p), "decision": decision(p)} for i, desc, s, dfree, p in tests])
    write(out, "hypothesis_tests.csv")
    whole = lambda v: int(v) if isinstance(v, (int, np.integer)) else round(float(v), 4)
    write(pd.DataFrame([{"test_id": i, "quantity": q, "value": whole(v)} for i, q, v in details], dtype=object),
          "hypothesis_details.csv")                          # extra file: the numbers quoted in README C-1


# ------------------------------------------------------------------ Task 4
def intervals_and_error_rates(closed):
    metro = closed[closed["city"].isin(METROS)]
    rows = []
    for c in METROS:
        v = metro.loc[metro["city"] == c, "resolution_hours"].to_numpy()
        n = len(v)
        half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
        rows.append({"city": c, "n": n, "mean": round(float(v.mean()), 4), "ci_low": round(float(v.mean() - half), 4),
                     "ci_high": round(float(v.mean() + half), 4)})
    write(pd.DataFrame(rows), "confidence_intervals.csv")

    values = closed["resolution_hours"].to_numpy()
    out = []
    for true_mean, size in ((24, 40), (28, 40), (24, 160), (28, 160)):
        population = values - values.mean() + true_mean          # shifted so that its mean equals true_mean
        rng = np.random.default_rng(11)                          # created fresh for each scenario
        critical = stats.t.ppf(0.975, size - 1)
        rejected = 0
        for _ in range(2000):
            sample = rng.choice(population, size=size, replace=True)
            t = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(size))
            rejected += abs(t) > critical
        out.append({"true_mean": true_mean, "sample_size": size, "rejection_rate": rejected / 2000})
    write(pd.DataFrame(out), "error_rates.csv")


def chart_titles(closed):
    """Write the title (the stated finding) of each chart to outputs/chart_titles.csv. No figure is saved."""
    import matplotlib.pyplot as plt
    from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist
    tickets = pd.read_csv("data/clean/tickets.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    rows = []
    for name, fn, data in (("chart_city_bar", chart_city_bar, tickets), ("chart_resolution_hist", chart_resolution_hist, tickets),
                           ("chart_corr_heatmap", chart_corr_heatmap, features)):
        fig = fn(data)
        rows.append({"chart": name, "title": fig.axes[0].get_title()})
        plt.close(fig)
    write(pd.DataFrame(rows), "chart_titles.csv")


def main():
    os.makedirs("outputs", exist_ok=True)
    closed, agents = load()
    descriptives_and_outliers(closed)
    sampling_and_clt(closed)
    hypothesis_tests(closed, agents)
    intervals_and_error_rates(closed)
    chart_titles(closed)
    for name in ["descriptives.csv", "outliers.csv", "sampling.csv", "hypothesis_tests.csv", "confidence_intervals.csv",
                 "error_rates.csv"]:
        print("==", name)
        print(open("outputs/" + name).read())
    print(open("outputs/clt.json").read())


if __name__ == "__main__":
    main()

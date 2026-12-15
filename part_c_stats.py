"""Part C: statistical evidence on Part A's clean tickets.

Run from the repository root:  python part_c_stats.py
Closed tickets = rows of data/clean/tickets.csv with a non-empty resolution_hours.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def load_closed():
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["created_at"] = pd.to_datetime(closed["created_at"])
    return closed


def decision(p_value):
    return "reject_H0" if p_value < ALPHA else "fail_to_reject_H0"


def two_sided_t_p(t_stat, df):
    return float(2 * stats.t.sf(abs(t_stat), df))


# ---------- Task 1: describe and flag outliers ----------

def describe(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    rows = [("n", len(x)), ("mean", x.mean()), ("median", x.median()),
            ("std_sample", x.std(ddof=1)), ("std_population", x.std(ddof=0)),
            ("skew", x.skew()), ("q1", q1), ("q3", q3)]
    values = [(m, v if m == "n" else round(float(v), 4)) for m, v in rows]
    return pd.DataFrame(values, columns=["metric", "value"], dtype=object)  # object: n stays 3492, not 3492.0


def outliers(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"], dtype=object)  # parameter 3, not 3.0


# ---------- Task 2: sampling and the central limit theorem ----------

def city_tvd(sample, population):
    """Total variation distance between the city shares of a sample and of the population."""
    p = population["city"].value_counts(normalize=True)
    s = sample["city"].value_counts(normalize=True).reindex(p.index, fill_value=0.0)
    return float(0.5 * (p - s).abs().sum())


def sampling_table(df):
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    pop_mean = df["resolution_hours"].mean()
    rows = [(name, len(s), round(abs(s["resolution_hours"].mean() - pop_mean), 4), round(city_tvd(s, df), 4))
            for name, s in samples.items()]
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    se = float(values.std(ddof=0) / np.sqrt(50))
    sd_means = float(means.std(ddof=1))
    return {"empirical_sd_of_means": round(sd_means, 4), "theoretical_se": round(se, 4),
            "ratio": round(sd_means / se, 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
            "skew_of_population": round(float(pd.Series(values).skew()), 4)}


# ---------- Task 3: five hypothesis tests ----------

def hypothesis_tests(df, agents):
    x = df["resolution_hours"].to_numpy(dtype=float)
    rows = []

    # T1 one-sample t test, H0: mean = 24
    n = len(x)
    t1 = (x.mean() - 24.0) / (x.std(ddof=1) / np.sqrt(n))
    p1 = two_sided_t_p(t1, n - 1)
    rows.append(("T1", "One-sample t test: mean resolution time = 24 hours (closed tickets)", t1, n - 1, p1))

    # T2 two-sample: weekday vs weekend, Welch standard error with n1 + n2 - 2 degrees of freedom
    weekday = df.loc[df["created_at"].dt.dayofweek < 5, "resolution_hours"].to_numpy(dtype=float)
    weekend = df.loc[df["created_at"].dt.dayofweek >= 5, "resolution_hours"].to_numpy(dtype=float)
    se = np.sqrt(weekday.var(ddof=1) / len(weekday) + weekend.var(ddof=1) / len(weekend))
    t2 = (weekday.mean() - weekend.mean()) / se
    df2 = len(weekday) + len(weekend) - 2
    rows.append(("T2", "Two-sample t test: weekday vs weekend mean resolution time", t2, df2, two_sided_t_p(t2, df2)))

    # T3 paired t test on the 30 agents, H0: mean(before - after) = 0
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    rows.append(("T3", "Paired t test: agent hours_before - hours_after = 0", t3, len(d) - 1, two_sided_t_p(t3, len(d) - 1)))

    # T4 one-way ANOVA across the four metro cities; df column holds the between-groups value
    metro = df[df["city"].isin(METRO)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METRO]
    f_stat, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "One-way ANOVA: mean resolution time equal across four metro cities", f_stat, len(METRO) - 1, p4))

    # T5 chi-square test of independence: city vs channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "Chi-square test of independence: city vs channel (four metro cities)", chi2, dof, p5))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value"])
    out["statistic"] = out["statistic"].astype(float).round(4)
    out["p_value"] = out["p_value"].astype(float)
    out["decision"] = out["p_value"].apply(decision)
    return out


# ---------- Task 4: intervals and error rates ----------

def confidence_intervals(df):
    rows = []
    for city in METRO:
        v = df.loc[df["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(v)
        half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, round(v.mean(), 4), round(v.mean() - half, 4), round(v.mean() + half, 4)))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def rejection_rate(population, true_mean, sample_size, studies=2000):
    """Share of simulated studies in which the one-sample test of H0: mean = 24 rejects at the 5% level."""
    shifted = population - population.mean() + true_mean
    rng = np.random.default_rng(11)  # created fresh for each scenario
    critical = stats.t.ppf(0.975, sample_size - 1)
    rejects = 0
    for _ in range(studies):
        s = rng.choice(shifted, size=sample_size, replace=True)
        t = (s.mean() - 24.0) / (s.std(ddof=1) / np.sqrt(sample_size))
        rejects += abs(t) > critical
    return rejects / studies


def error_rates(values):
    rows = [(m, n, round(rejection_rate(values, m, n), 4)) for m, n in [(24, 40), (28, 40), (24, 160), (28, 160)]]
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    agents = pd.read_csv("data/agents.csv")
    x = df["resolution_hours"]
    print("Closed tickets:", len(df))

    describe(x).to_csv("outputs/descriptives.csv", index=False)
    outliers(x).to_csv("outputs/outliers.csv", index=False)
    sampling_table(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(x.to_numpy(dtype=float)), f, indent=2)
    tests = hypothesis_tests(df, agents)
    tests.to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(x.to_numpy(dtype=float)).to_csv("outputs/error_rates.csv", index=False)

    for name in ["descriptives", "outliers", "sampling", "confidence_intervals", "error_rates"]:
        print("\n%s.csv" % name)
        print(pd.read_csv("outputs/%s.csv" % name).to_string(index=False))
    print("\nhypothesis_tests.csv")
    print(tests[["test_id", "statistic", "df", "p_value", "decision"]].to_string(index=False))
    print("\nclt.json:", open("outputs/clt.json").read().replace("\n", " "))


if __name__ == "__main__":
    main()

"""Part B, task 4: recompute the SQL answers in pandas and DuckDB and check that every engine agrees.

Run after build_db.py:  python part_b_reconcile.py

Why the comparison allows a difference of 0.01: SQLite's ROUND() rounds a half away from zero,
while pandas' round() rounds a half to the even digit. On an exact half the two engines can differ
by 0.01 (S1861 in q08: SQLite -15.63, pandas -15.62). The test is therefore
abs(a - b) <= 0.01 + 1e-9, because abs(-15.63 - -15.62) is 0.010000000000001563 in floating point.

Writes: outputs/sql_pandas_reconciliation.csv, outputs/q01_unpaged_rows.txt,
        outputs/engine_comparison.csv, outputs/subscriber_features.csv
"""
import os
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def load_queries(path="queries.sql"):
    """Split queries.sql into {name: sql} exactly the way run_queries.py does."""
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def frames_match(a, b):
    """Same columns, same row count, text equal, numbers within TOL (NaN equals NaN)."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.allclose(a[col].astype(float), b[col].astype(float), atol=TOL, rtol=0, equal_nan=True):
                return False
        elif a[col].astype(str).tolist() != b[col].astype(str).tolist():
            return False
    return True


# ---------- the same answers computed with pandas ----------

def pandas_q02(subs, plans):
    m = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    out = m.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", "mean"),
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (out["churn_rate_pct"] * 100.0).round(2)
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q03(subs, plans):
    m = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    out = m.groupby(["plan_id", "plan_name"], as_index=False).agg(subscribers=("subscriber_id", "count"))
    return out.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).reset_index(drop=True)
    g = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = g.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g.transform("mean").round(2)
    out = d[d["row_num"] <= 3]
    return out.sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    grouped = u.groupby("subscriber_id")["data_gb"]
    u["usage_sep_gb"] = grouped.shift(1)
    u["usage_3m_avg_gb"] = grouped.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    oct_rows = u[u["month"] == "2026-10"].copy()
    oct_rows["usage_oct_gb"] = oct_rows["data_gb"]
    oct_rows["usage_change_pct"] = (100.0 * (oct_rows["usage_oct_gb"] - oct_rows["usage_sep_gb"])
                                    / oct_rows["usage_sep_gb"]).round(2)
    oct_rows["usage_3m_avg_gb"] = oct_rows["usage_3m_avg_gb"].round(2)
    cols = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
    return oct_rows[cols].sort_values("subscriber_id").reset_index(drop=True)


def best_of(fn, repeats=3):
    """Smallest wall-clock time of a few runs, in seconds (informational only)."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return round(min(times), 6)


def main():
    os.makedirs("outputs", exist_ok=True)
    queries = load_queries()
    conn = sqlite3.connect("data/care.db")
    conn.execute("PRAGMA foreign_keys = ON")

    def sql(name):
        return pd.read_sql_query(queries[name], conn)

    subs = pd.read_sql_query("SELECT * FROM subscribers", conn)
    plans = pd.read_sql_query("SELECT * FROM plans", conn)
    tickets = pd.read_sql_query("SELECT * FROM tickets", conn)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", conn)

    # the feature table that Part D trains on is the output of q09
    sql("q09_features").to_csv("outputs/subscriber_features.csv", index=False)

    # q01 without LIMIT / OFFSET
    unpaged = re.sub(r"\s*LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", queries["q01_filter"], flags=re.I)
    assert unpaged != queries["q01_filter"], "LIMIT/OFFSET not found in q01"
    n_unpaged = len(pd.read_sql_query(unpaged, conn))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % n_unpaged)

    # DuckDB works on the same DataFrames
    duck = duckdb.connect(":memory:")
    duck.register("subscribers", subs)
    duck.register("monthly_usage", usage)

    checks = [
        ("q02", "pandas", sql("q02_plan_summary"), pandas_q02(subs, plans)),
        ("q03", "pandas", sql("q03_plan_leftjoin"), pandas_q03(subs, plans)),
        ("q05", "pandas", sql("q05_set_operations"), pandas_q05(tickets)),
        ("q07", "pandas", sql("q07_top_per_city"), pandas_q07(subs)),
        ("q08", "pandas", sql("q08_usage_trend"), pandas_q08(usage)),
        ("q07", "duckdb", sql("q07_top_per_city"), duck.execute(queries["q07_top_per_city"]).df()),
    ]
    rows = [{"query": q, "engine": e, "rows_sql": len(a), "rows_other": len(b), "match": bool(frames_match(a, b))}
            for q, e, a, b in checks]
    rec = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    rec.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    timing = [
        ("sqlite", "q07", best_of(lambda: sql("q07_top_per_city"))),
        ("pandas", "q07", best_of(lambda: pandas_q07(subs))),
        ("duckdb", "q07", best_of(lambda: duck.execute(queries["q07_top_per_city"]).df())),
        ("sqlite", "q08", best_of(lambda: sql("q08_usage_trend"))),
        ("pandas", "q08", best_of(lambda: pandas_q08(usage))),
        ("duckdb", "q08", best_of(lambda: duck.execute(queries["q08_usage_trend"]).df())),
    ]
    pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)
    conn.close()
    duck.close()

    print(rec.to_string(index=False))
    print("q01 rows without LIMIT/OFFSET:", n_unpaged)
    print(pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_string(index=False))
    if not rec["match"].all():
        raise SystemExit("Reconciliation FAILED: at least one engine disagrees with SQLite")


if __name__ == "__main__":
    main()

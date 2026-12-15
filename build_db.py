"""Part B, tasks 1 and 2: build data/care.db from the clean files and prove the constraints work.

Run from the repository root:  python build_db.py
Writes data/care.db (git-ignored), outputs/db_counts.csv and outputs/constraint_tests.csv.
"""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect():
    """Every connection must switch foreign-key enforcement on; SQLite leaves it off by default."""
    conn = sqlite3.connect(DB_PATH, isolation_level=None)  # autocommit; transactions are explicit
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def read_text(path):
    """Read a CSV with every cell kept as text, so that empty strings stay visible."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def empty_to_none(series):
    return series.where(series != "", None)


def load_tables(conn):
    plans = read_text("data/plans.csv")
    plans["monthly_price_inr"] = plans["monthly_price_inr"].astype(float)
    plans["data_cap_gb"] = plans["data_cap_gb"].astype(float)

    agents = read_text("data/agents.csv")
    agents["hours_before"] = agents["hours_before"].astype(float)
    agents["hours_after"] = agents["hours_after"].astype(float)

    subs = read_text("data/clean/subscribers.csv")
    # the *_imputed, billing_mismatch and signup_date_invalid bookkeeping columns stay out of the database
    subs = subs[["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                 "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
                 "cancellation_reason", "retention_offer_declined", "churned"]].copy()
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        subs[col] = subs[col].astype(int)
    subs["monthly_charges_inr"] = subs["monthly_charges_inr"].astype(float)
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0}).astype(int)
    subs["signup_date"] = empty_to_none(subs["signup_date"])
    subs["cancellation_reason"] = empty_to_none(subs["cancellation_reason"])

    tickets = read_text("data/clean/tickets.csv")
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"], errors="coerce")

    usage = read_text("data/clean/monthly_usage.csv")
    usage["data_gb"] = usage["data_gb"].astype(float)

    # parents first, so every foreign key has its target row (to_sql commits each table itself)
    for name, df in [("plans", plans), ("agents", agents), ("subscribers", subs),
                     ("tickets", tickets), ("monthly_usage", usage)]:
        df.to_sql(name, conn, if_exists="append", index=False)


def table_counts(conn):
    return [(t, conn.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in TABLES]


def run_constraint_tests(conn):
    """Five inserts that must fail and one that must fall back on defaults. Every insert is rolled back."""
    sub_sql = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
               "monthly_charges_inr, autopay, retention_offer_declined, churned%s) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?%s)")
    full_sub_sql = sub_sql % (", support_calls_30d", ", ?")
    existing_phone = conn.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    ticket_sql = ("INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, "
                  "agent_id, resolution_hours, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")

    # each test changes exactly one thing, so the constraint named in the message is the only one that can fire
    attempts = [
        ("fk_unknown_plan", full_sub_sql,
         ("S_T1", "Test One", "9000000001", "Delhi", "P99", "one-year", 12, 499.0, 1, 0, 0, 0)),
        ("pk_duplicate", full_sub_sql,
         ("S0001", "Test Two", "9000000002", "Delhi", "P01", "one-year", 12, 499.0, 1, 0, 0, 0)),
        ("unique_phone", full_sub_sql,
         ("S_T3", "Test Three", existing_phone, "Delhi", "P01", "one-year", 12, 499.0, 1, 0, 0, 0)),
        ("not_null_name", full_sub_sql,
         ("S_T4", None, "9000000004", "Delhi", "P01", "one-year", 12, 499.0, 1, 0, 0, 0)),
        ("fk_unknown_subscriber", ticket_sql,
         ("T_T5", "S9999", "2026-10-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 5.0, "test")),
    ]

    rows = []
    for name, sql, params in attempts:
        conn.execute("BEGIN")
        try:
            conn.execute(sql, params)
            rows.append({"test": name, "raised": False, "message": "no error"})
        except sqlite3.IntegrityError as exc:
            rows.append({"test": name, "raised": True, "message": str(exc)})
        finally:
            conn.execute("ROLLBACK")

    # defaults: leave out country and support_calls_30d and read back what the database filled in
    conn.execute("BEGIN")
    try:
        conn.execute(sub_sql % ("", ""),
                     ("S_T6", "Test Six", "9000000006", "Delhi", "P01", "one-year", 12, 499.0, 1, 0, 0))
        country, calls = conn.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S_T6'").fetchone()
        rows.append({"test": "defaults", "raised": False,
                     "message": "country=%s;support_calls_30d=%s" % (country, calls)})
    finally:
        conn.execute("ROLLBACK")
    return rows


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = connect()
    with open("schema.sql", encoding="utf-8") as f:
        conn.executescript(f.read())
    load_tables(conn)

    counts = table_counts(conn)
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)

    tests = run_constraint_tests(conn)
    pd.DataFrame(tests, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)

    assert table_counts(conn) == counts, "a test insert was not rolled back"
    conn.close()

    print("Loaded:", ", ".join("%s=%d" % c for c in counts))
    for t in tests:
        print("  %-22s raised=%-5s %s" % (t["test"], t["raised"], t["message"]))


if __name__ == "__main__":
    main()

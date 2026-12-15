import hashlib
import json
import os
import random
import re
import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, safe_float, safe_int, validate_record

MISSING_TOKENS = {"", "NA", "null", "None"}

def is_missing_str(val):
    if val is None:
        return True
    s = str(val).strip()
    return s == "" or s in MISSING_TOKENS


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(raw_df, valid_plans):
    rows = len(raw_df)
    exact_dups = int(raw_df.duplicated(keep="first").sum())
    after_exact = raw_df.drop_duplicates(keep="first")
    key_dups = int(after_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    missing_tenure = int(raw_df["tenure_months"].apply(is_missing_str).sum())
    missing_charges = int(raw_df["monthly_charges_inr"].apply(is_missing_str).sum())
    missing_calls = int(raw_df["support_calls_30d"].apply(is_missing_str).sum())
    missing_plan = int(raw_df["plan_id"].apply(is_missing_str).sum())

    contract_distinct = int(raw_df["contract"].nunique(dropna=False))
    city_distinct = int(raw_df["city"].nunique(dropna=False))

    tenure_out = 0
    charges_nonpos = 0
    billing_mismatch = 0
    unknown_plan = 0

    for _, r in raw_df.iterrows():
        t_raw = r["tenure_months"]
        c_raw = r["monthly_charges_inr"]
        b_raw = r["total_billed_inr"]
        p_raw = r["plan_id"]

        t_val = None if is_missing_str(t_raw) else safe_int(t_raw)
        c_val = None if is_missing_str(c_raw) else safe_float(c_raw)
        b_val = None if is_missing_str(b_raw) else safe_float(b_raw)

        t_in_range = False
        if t_val is not None:
            if t_val < 1 or t_val > 72:
                tenure_out += 1
            else:
                t_in_range = True

        c_pos = False
        if c_val is not None:
            if c_val <= 0:
                charges_nonpos += 1
            else:
                c_pos = True

        if t_in_range and c_pos and b_val is not None:
            if abs(b_val - (t_val * c_val)) > 1e-6:
                billing_mismatch += 1

        if not is_missing_str(p_raw) and str(p_raw).strip() not in valid_plans:
            unknown_plan += 1

    parsed_dates = pd.to_datetime(raw_df["signup_date"], errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    audit_rows = [
        ("rows", rows),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct),
        ("city_distinct_raw", city_distinct),
        ("tenure_out_of_range", tenure_out),
        ("monthly_charges_not_positive", charges_nonpos),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]
    return pd.DataFrame(audit_rows, columns=["check", "value"])


def run_validation(records, stage):
    pair_counts = {}
    rows_with_any = 0
    for rec in records:
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_any += 1
            for field, rule in v:
                pair_counts[(field, rule)] = pair_counts.get((field, rule), 0) + 1

    out = []
    for (field, rule), count in sorted(pair_counts.items()):
        out.append({"stage": stage, "field": field, "rule": rule, "violations": count})
    out.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return out


def clean_pipeline():
    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    usage_df = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    audit_df = run_audit(raw_df, valid_plans)
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    raw_val_rows = run_validation(raw_df.to_dict(orient="records"), "raw")

    df = raw_df.copy()
    for col in df.columns:
        df[col] = df[col].apply(lambda x: re.sub(r"\s+", " ", str(x).strip()))

    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].apply(lambda x: "" if x in MISSING_TOKENS else x)

    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].apply(lambda x: re.sub(r"\D", "", x)[-10:])

    def norm_contract(c):
        c2 = c.lower().replace(" ", "-")
        if c2 == "mnth-to-month":
            return "month-to-month"
        return c2

    df["contract"] = df["contract"].apply(norm_contract)
    df["city"] = df["city"].str.title()

    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = before_exact - len(df)

    df["_row_order"] = range(len(df))
    df = df.sort_values(by=["subscriber_id", "last_updated", "_row_order"], ascending=[True, True, True])
    before_key = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_duplicates_dropped = before_key - len(df)
    df = df.drop(columns=["_row_order"]).sort_values("subscriber_id").reset_index(drop=True)

    rejected_records = []
    keep_mask = []
    for _, r in df.iterrows():
        pid = r["plan_id"]
        sid = r["subscriber_id"]
        if pid == "":
            rejected_records.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
            keep_mask.append(False)
        elif pid not in valid_plans:
            rejected_records.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})
            keep_mask.append(False)
        else:
            keep_mask.append(True)

    rejected_subscribers = int(sum(not m for m in keep_mask))
    df = df[keep_mask].reset_index(drop=True)

    tenure_vals = []
    charges_vals = []
    calls_vals = []
    billed_vals = []

    tenure_imp_flags = []
    charges_imp_flags = []
    calls_imp_flags = []

    for _, r in df.iterrows():
        t = safe_int(r["tenure_months"])
        if t is None or t < 1 or t > 72:
            tenure_vals.append(np.nan)
            tenure_imp_flags.append(True)
        else:
            tenure_vals.append(float(t))
            tenure_imp_flags.append(False)

        c = safe_float(r["monthly_charges_inr"])
        if c is None or c <= 0:
            charges_vals.append(np.nan)
            charges_imp_flags.append(True)
        else:
            charges_vals.append(float(c))
            charges_imp_flags.append(False)

        sc = safe_int(r["support_calls_30d"])
        if sc is None:
            calls_vals.append(np.nan)
            calls_imp_flags.append(True)
        else:
            calls_vals.append(float(sc))
            calls_imp_flags.append(False)

        tb = safe_float(r["total_billed_inr"])
        billed_vals.append(np.nan if tb is None else float(tb))

    df["tenure_months"] = tenure_vals
    df["monthly_charges_inr"] = charges_vals
    df["support_calls_30d"] = calls_vals
    df["_total_billed_num"] = billed_vals

    df["tenure_months_imputed"] = tenure_imp_flags
    df["monthly_charges_inr_imputed"] = charges_imp_flags
    df["support_calls_30d_imputed"] = calls_imp_flags

    tenure_median = float(df["tenure_months"].median())
    calls_median = float(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(calls_median)
    df["monthly_charges_inr"] = df.apply(
        lambda r: plan_medians[r["plan_id"]] if pd.isna(r["monthly_charges_inr"]) else r["monthly_charges_inr"],
        axis=1,
    )

    parsed_sd = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_sd.isna()
    df["signup_date"] = parsed_sd.dt.strftime("%Y-%m-%d").fillna("")

    billing_mismatch = []
    for _, r in df.iterrows():
        if r["tenure_months_imputed"] or r["monthly_charges_inr_imputed"] or pd.isna(r["_total_billed_num"]):
            billing_mismatch.append(False)
        else:
            expected = r["tenure_months"] * r["monthly_charges_inr"]
            billing_mismatch.append(abs(r["_total_billed_num"] - expected) > 1e-6)
    df["billing_mismatch"] = billing_mismatch

    df["tenure_months"] = df["tenure_months"].round().astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].round().astype(int)
    df["retention_offer_declined"] = df["retention_offer_declined"].apply(safe_int).astype(int)
    df["churned"] = df["churned"].apply(safe_int).astype(int)

    sub_cols = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid",
    ]
    df = df.sort_values("subscriber_id").reset_index(drop=True)[sub_cols]

    clean_as_str = df.astype(str).to_dict(orient="records")
    clean_val_rows = run_validation(clean_as_str, "clean")
    val_df = pd.DataFrame(raw_val_rows + clean_val_rows, columns=["stage", "field", "rule", "violations"])
    val_df.to_csv("outputs/validation_report.csv", index=False)

    os.makedirs("data/clean", exist_ok=True)
    df.to_csv("data/clean/subscribers.csv", index=False)

    valid_subs = set(df["subscriber_id"])

    api = MockTicketAPI()
    tickets, _ = fetch_all(api=api, per_page=50, sleep=lambda s: None)
    clean_tickets = []
    rejected_tickets = 0
    for t in tickets:
        if t["subscriber_id"] not in valid_subs:
            rejected_tickets += 1
            rejected_records.append({"entity": "ticket", "record_id": t["ticket_id"], "reason": "orphan_subscriber"})
        else:
            row = dict(t)
            row["created_at"] = pd.to_datetime(row["created_at"]).strftime("%Y-%m-%dT%H:%M:%S")
            row["resolution_hours"] = "" if row["resolution_hours"] is None else row["resolution_hours"]
            clean_tickets.append(row)

    ticket_cols = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text",
    ]
    tickets_df = pd.DataFrame(clean_tickets)[ticket_cols].sort_values("ticket_id").reset_index(drop=True)
    tickets_df.to_csv("data/clean/tickets.csv", index=False)

    clean_usage = []
    rejected_usage_rows = 0
    for _, r in usage_df.iterrows():
        sid = r["subscriber_id"].strip()
        m = r["month"].strip()
        if sid not in valid_subs:
            rejected_usage_rows += 1
            rejected_records.append(
                {"entity": "monthly_usage", "record_id": f"{sid}|{m}", "reason": "orphan_subscriber"}
            )
        else:
            clean_usage.append({"subscriber_id": sid, "month": m, "data_gb": r["data_gb"].strip()})

    clean_usage_df = pd.DataFrame(clean_usage, columns=["subscriber_id", "month", "data_gb"])
    clean_usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    rej_df = pd.DataFrame(rejected_records, columns=["entity", "record_id", "reason"])
    rej_df.to_csv("outputs/rejected_rows.csv", index=False)

    summary = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(rejected_subscribers),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(df)),
        "tickets_out": int(len(tickets_df)),
        "usage_rows_out": int(len(clean_usage_df)),
        "rejected_tickets": int(rejected_tickets),
        "rejected_usage_rows": int(rejected_usage_rows),
    }
    return df, summary


def run_imputation_experiment(clean_df):
    eligible = clean_df[~clean_df["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(eligible)
    rng = random.Random(7)
    hidden_idx = set(rng.sample(range(n), 200))

    train = eligible[~eligible.index.isin(hidden_idx)]
    test = eligible[eligible.index.isin(hidden_idx)]

    g_mean = float(train["monthly_charges_inr"].mean())
    g_med = float(train["monthly_charges_inr"].median())
    p_med = train.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    true_vals = test["monthly_charges_inr"].to_numpy(dtype=float)
    pred_mean = np.full(len(test), g_mean, dtype=float)
    pred_med = np.full(len(test), g_med, dtype=float)
    pred_plan = test["plan_id"].map(p_med).to_numpy(dtype=float)

    exp_rows = [
        ("global_mean", round(float(np.mean(np.abs(true_vals - pred_mean))), 2)),
        ("global_median", round(float(np.mean(np.abs(true_vals - pred_med))), 2)),
        ("plan_median", round(float(np.mean(np.abs(true_vals - pred_plan))), 2)),
    ]
    pd.DataFrame(exp_rows, columns=["strategy", "mae_inr"]).to_csv("outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    clean_df, summary = clean_pipeline()
    hash1 = file_sha256("data/clean/subscribers.csv")

    clean_df, summary = clean_pipeline()
    hash2 = file_sha256("data/clean/subscribers.csv")

    summary["sha256_run1"] = hash1
    summary["sha256_run2"] = hash2
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    run_imputation_experiment(clean_df)


if __name__ == "__main__":
    main()
"""Part E5: the priority queue, joined to Part D's churn scores.

Run after part_e_extract.py and part_d_model.py:  python part_e_queue.py
"""
import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def build_queues(extractions, tickets, scores):
    accepted = extractions[extractions["status"] == "accepted"]
    df = (accepted.merge(tickets[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id", how="inner")
          .merge(scores, on="subscriber_id", how="left"))
    assert df["risk_band"].notna().all(), "an accepted ticket has no churn score"
    df["u"] = df["urgency"].map(URGENCY_RANK)
    df["b"] = df["risk_band"].map(BAND_RANK)
    # sort on the whole key tuple so that no tie remains (ticket_id is unique)
    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    return urgency_only, risk_aware


def queue_churn_rate(queue, churn_by_subscriber):
    distinct = queue["subscriber_id"].drop_duplicates()
    return int(len(distinct)), float(churn_by_subscriber.loc[distinct].mean())


def main():
    os.makedirs("outputs", exist_ok=True)
    extractions = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    churn_by_subscriber = features.set_index("subscriber_id")["churned"]

    urgency_only, risk_aware = build_queues(extractions, tickets, scores)
    cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[cols].to_csv("outputs/priority_queue.csv", index=False)

    n_u, rate_u = queue_churn_rate(urgency_only, churn_by_subscriber)
    n_r, rate_r = queue_churn_rate(risk_aware, churn_by_subscriber)
    base = float(churn_by_subscriber.mean())
    evaluation = {
        "base_churn_rate": round(base, 4),
        "urgency_only_distinct_subscribers": n_u,
        "urgency_only_churn_rate": round(rate_u, 4),
        "risk_aware_distinct_subscribers": n_r,
        "risk_aware_churn_rate": round(rate_r, 4),
        "risk_aware_lift": round(rate_r / base, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print("Accepted extractions joined:", len(extractions[extractions["status"] == "accepted"]))
    print(json.dumps(evaluation, indent=2))
    print("\nRisk-aware queue (first 5):\n" + risk_aware[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()

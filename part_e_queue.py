"""Part E5: the priority queue, urgency only against risk aware.

Takes the accepted extractions of extraction_results.csv, attaches created_at and subscriber_id (clean tickets) and the
subscriber's risk_band and churn_probability (Part D's churn_scores.csv), and builds two queues of 25 tickets.
Run (after Parts A to E1 and D):  python part_e_queue.py
Writes outputs/priority_queue.csv (the risk-aware queue) and outputs/queue_evaluation.json.
"""
import json
import os

import pandas as pd

QUEUE_SIZE = 25
URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}


def build_queues():
    results = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    accepted = results[results["status"] == "accepted"][["ticket_id", "issue_type", "urgency"]]
    tickets = pd.read_csv("data/clean/tickets.csv", parse_dates=["created_at"])[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    df = accepted.merge(tickets, on="ticket_id").merge(scores, on="subscriber_id")
    df["urgency_rank"] = df["urgency"].map(URGENCY_RANK)
    df["band_rank"] = df["risk_band"].map(BAND_RANK)
    # sort on the whole key tuple: ticket_id is unique, so no tie remains
    urgency_only = df.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    return df, urgency_only, risk_aware


def churn_rate(queue, churned_by_subscriber):
    """Share of the queue's distinct subscribers who have churned = 1 in the feature table."""
    subscribers = queue["subscriber_id"].drop_duplicates()
    return len(subscribers), float(churned_by_subscriber.loc[subscribers].mean())


def main():
    os.makedirs("outputs", exist_ok=True)
    df, urgency_only, risk_aware = build_queues()
    features = pd.read_csv("outputs/subscriber_features.csv").set_index("subscriber_id")
    churned = features["churned"]

    n_u, rate_u = churn_rate(urgency_only, churned)
    n_r, rate_r = churn_rate(risk_aware, churned)
    base = float(churned.mean())
    evaluation = {"base_churn_rate": round(base, 4),
                  "urgency_only_distinct_subscribers": n_u, "urgency_only_churn_rate": round(rate_u, 4),
                  "risk_aware_distinct_subscribers": n_r, "risk_aware_churn_rate": round(rate_r, 4),
                  "risk_aware_lift": round(rate_r / base, 2),
                  "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False, lineterminator="\n")
    print(len(df), "accepted extractions with a risk band")
    print(json.dumps(evaluation, indent=2))
    print(risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()

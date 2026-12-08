"""Part A: audit, clean and measure.

Run (after part_a_ingest.py):  python part_a_clean.py
Writes data/clean/{subscribers,tickets,monthly_usage}.csv and outputs/{audit_report,rejected_rows,clean_log,
imputation_experiment}.csv/json. Every number in those files is computed here.
"""
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

import part_a_ingest as ingest

RAW_SUBSCRIBERS = "data/raw_subscribers.csv"
MISSING = {"", "NA", "null", "None"}
OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
            "signup_date_invalid"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
               "resolution_hours", "text"]


def read_str(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# --------------------------------------------------------------------------- audit
def is_missing(series):
    return series.str.strip().isin(MISSING)


def audit(raw, plans):
    """The 14 audit checks of the raw subscriber export, in the order the brief lists them."""
    tenure = pd.to_numeric(raw["tenure_months"].str.strip(), errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"].str.strip(), errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"].str.strip(), errors="coerce")
    comparable = tenure.between(1, 72) & (charges > 0)
    plan_ok = raw["plan_id"].str.strip().isin(set(plans["plan_id"]))
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(raw.drop_duplicates().duplicated("subscriber_id").sum())),
        ("missing_tenure_months", int(is_missing(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & (charges <= 0)).sum())),
        ("billing_total_mismatch", int((comparable & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"].str.strip(), errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~is_missing(raw["plan_id"]) & ~plan_ok).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# --------------------------------------------------------------------------- cleaning steps (each works on a copy)
def trim_all(df):
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def mark_missing(df):
    """'', NA, null, None -> missing in every column except cancellation_reason (empty is legitimate there)."""
    df = df.copy()
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].isin(MISSING), np.nan)
    return df


def normalise_text(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .str.replace("mnth-to-month", "month-to-month", regex=False))
    df["city"] = df["city"].str.title()
    return df


def drop_duplicates(df):
    """Exact duplicates (keep first), then repeated keys (keep the latest last_updated; on a tie the later file row)."""
    df = df.copy()
    df["_order"] = range(len(df))
    n0 = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "_order"], keep="first")
    n1 = len(df)
    df = df.sort_values(["subscriber_id", "last_updated", "_order"], kind="stable")
    df = df.drop_duplicates(subset="subscriber_id", keep="last")
    return df.drop(columns="_order"), n0 - n1, n1 - len(df)


def reject_bad_plans(df, plans):
    df = df.copy()
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(set(plans["plan_id"]))
    rejected = ([("subscriber", i, "missing_plan_id") for i in df.loc[missing, "subscriber_id"]] +
                [("subscriber", i, "unknown_plan_id") for i in df.loc[unknown, "subscriber_id"]])
    return df.loc[~(missing | unknown)].copy(), rejected


def convert_numeric(df):
    """Numeric columns; impossible tenure and non-positive charges become missing. Adds the *_imputed flags."""
    df = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
                "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()
    return df


def impute(df):
    df = df.copy()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def fix_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def flag_billing_mismatch(df):
    """total_billed_inr != tenure x charges, only where neither tenure nor charges was imputed. No total is altered."""
    df = df.copy()
    usable = ~(df["tenure_months_imputed"] | df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = usable & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def clean_subscribers(raw, plans):
    """Run every cleaning rule, in the brief's order. Returns (clean_df, counters, rejected_records)."""
    df = trim_all(raw)
    df = mark_missing(df)
    df = normalise_text(df)
    df, exact, stale = drop_duplicates(df)
    df, rejected = reject_bad_plans(df, plans)
    df = convert_numeric(df)
    df = impute(df)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)                  # a column that held NaN is float64 until cast: 30, not 30.0
    if (df["monthly_charges_inr"] % 1 == 0).all():
        df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    df = fix_dates(df)
    df = flag_billing_mismatch(df)
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    counters = {
        "exact_duplicates_dropped": exact,
        "stale_key_duplicates_dropped": stale,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df[OUT_COLS], counters, rejected


def write_subscribers(df, path="data/clean/subscribers.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# --------------------------------------------------------------------------- tickets and usage
def clean_tickets(clean_ids):
    rows, _ = ingest.run_ingest()                       # paginated, rate limited, de-duplicated
    df = pd.DataFrame(rows, columns=TICKET_COLS)
    keep = df["subscriber_id"].isin(clean_ids)
    rejected = [("ticket", t, "orphan_subscriber") for t in sorted(df.loc[~keep, "ticket_id"])]
    df = df.loc[keep].copy()
    df["created_at"] = pd.to_datetime(df["created_at"])
    df = df.sort_values("ticket_id").reset_index(drop=True)
    return df[TICKET_COLS], rejected


def clean_usage(clean_ids):
    df = read_str("data/monthly_usage.csv")
    keep = df["subscriber_id"].isin(clean_ids)
    bad = df.loc[~keep]
    rejected = [("monthly_usage", "%s|%s" % (s, m), "orphan_subscriber")
                for s, m in sorted(zip(bad["subscriber_id"], bad["month"]))]
    return df.loc[keep].reset_index(drop=True), rejected


# --------------------------------------------------------------------------- imputation experiment
def imputation_experiment(clean, path="outputs/imputation_experiment.csv"):
    """Hide 200 known charges (random.Random(7)) and impute them three ways from the remaining rows."""
    known = clean.loc[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hide = rng.sample(range(len(known)), 200)
    hidden, rest = known.loc[hide], known.drop(index=hide)
    truth = hidden["monthly_charges_inr"].astype(float)
    plan_median = rest.groupby("plan_id")["monthly_charges_inr"].median()
    guesses = {
        "global_mean": pd.Series(rest["monthly_charges_inr"].mean(), index=hidden.index),
        "global_median": pd.Series(rest["monthly_charges_inr"].median(), index=hidden.index),
        "plan_median": hidden["plan_id"].map(plan_median),
    }
    rows = [{"strategy": name, "mae_inr": round(float((truth - guess).abs().mean()), 2)} for name, guess in guesses.items()]
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    return rows


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    raw = read_str(RAW_SUBSCRIBERS)
    plans = read_str("data/plans.csv")

    audit(raw, plans).to_csv("outputs/audit_report.csv", index=False, lineterminator="\n")

    # two separate full runs of the cleaning code: the written file must be byte-identical
    clean1, counters1, rejected_subs = clean_subscribers(raw, plans)
    sha1 = write_subscribers(clean1)
    clean, counters, rejected_subs = clean_subscribers(raw, plans)
    sha2 = write_subscribers(clean)
    assert counters == counters1 and sha1 == sha2, "cleaning is not repeatable"

    clean_ids = set(clean["subscriber_id"])
    tickets, rejected_tickets = clean_tickets(clean_ids)
    tickets.to_csv("data/clean/tickets.csv", index=False, lineterminator="\n")
    usage, rejected_usage = clean_usage(clean_ids)
    usage.to_csv("data/clean/monthly_usage.csv", index=False, lineterminator="\n")

    rejected = rejected_subs + rejected_tickets + rejected_usage
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False, lineterminator="\n")

    log = dict(counters)
    log.update(tickets_out=len(tickets), usage_rows_out=len(usage), rejected_tickets=len(rejected_tickets),
               rejected_usage_rows=len(rejected_usage), sha256_run1=sha1, sha256_run2=sha2)
    ordered = ["exact_duplicates_dropped", "stale_key_duplicates_dropped", "rejected_subscribers", "imputed_tenure_months",
               "imputed_monthly_charges_inr", "imputed_support_calls_30d", "billing_mismatch_flagged",
               "signup_date_invalid_flagged", "subscribers_out", "tickets_out", "usage_rows_out", "rejected_tickets",
               "rejected_usage_rows", "sha256_run1", "sha256_run2"]
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump({k: log[k] for k in ordered}, f, indent=2)

    print(json.dumps({k: log[k] for k in ordered}, indent=2))
    print(imputation_experiment(clean))


if __name__ == "__main__":
    main()

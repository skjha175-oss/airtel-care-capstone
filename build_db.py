"""Part B, Tasks 1 and 2: build data/care.db from the clean files and prove the constraints work.

Run (after Part A):  python build_db.py
Writes data/care.db (binary, git-ignored), outputs/db_counts.csv and outputs/constraint_tests.csv.
"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"


def read_str(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def number(text):
    """'299' -> 299 (int), '28.1' -> 28.1 (float); keeps whole numbers whole."""
    value = float(text)
    return int(value) if value == int(value) else value


def or_none(text):
    return text if text != "" else None


def connect():
    con = sqlite3.connect(DB, isolation_level=None)       # autocommit; transactions are opened explicitly below
    con.execute("PRAGMA foreign_keys = ON")               # foreign keys are enforced per connection
    return con


def load(con):
    plans = read_str("data/plans.csv")
    agents = read_str("data/agents.csv")
    subs = read_str("data/clean/subscribers.csv")
    tickets = read_str("data/clean/tickets.csv")
    usage = read_str("data/clean/monthly_usage.csv")
    con.execute("BEGIN")
    con.executemany("INSERT INTO plans VALUES (?,?,?,?,?)",
                    [(r.plan_id, r.plan_name, r.line, int(r.monthly_price_inr), int(r.data_cap_gb)) for r in plans.itertuples()])
    con.executemany("INSERT INTO agents VALUES (?,?,?,?,?)",
                    [(r.agent_id, r.agent_name, r.city, float(r.hours_before), float(r.hours_after)) for r in agents.itertuples()])
    # the bookkeeping columns (*_imputed, billing_mismatch, signup_date_invalid) stay out of the database
    con.executemany(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr,"
        " support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(r.subscriber_id, r.name, r.phone, r.city, r.plan_id, r.contract, int(r.tenure_months), number(r.monthly_charges_inr),
          int(r.support_calls_30d), 1 if r.autopay == "Yes" else 0, or_none(r.signup_date), or_none(r.cancellation_reason),
          int(r.retention_offer_declined), int(r.churned)) for r in subs.itertuples()])
    con.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(r.ticket_id, r.subscriber_id, r.created_at, r.category, r.channel, r.priority, r.city, r.agent_id,
                      float(r.resolution_hours) if r.resolution_hours != "" else None, r.text) for r in tickets.itertuples()])
    con.executemany("INSERT INTO monthly_usage VALUES (?,?,?)",
                    [(r.subscriber_id, r.month, float(r.data_gb)) for r in usage.itertuples()])
    con.execute("COMMIT")


NEW_SUB = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr,"
           " autopay, retention_offer_declined, churned{extra}) VALUES (?,?,?,?,?,?,?,?,?,?,?{marks})")


def try_insert(con, sql, params):
    """Run one insert inside a transaction that is always rolled back. Returns (raised, message)."""
    con.execute("BEGIN")
    try:
        con.execute(sql, params)
        return False, ""
    except sqlite3.IntegrityError as err:
        return True, str(err)
    finally:
        con.execute("ROLLBACK")


def constraint_tests(con):
    base = ["Test User", "9000000001", "Delhi", "P01", "month-to-month", 12, 299, 1, 0, 0]
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    sub_sql = NEW_SUB.format(extra="", marks="")

    def sub(sid, **over):
        row = {"name": base[0], "phone": base[1], "city": base[2], "plan_id": base[3]}
        row.update(over)
        return (sid, row["name"], row["phone"], row["city"], row["plan_id"], *base[4:])

    tests = [
        ("fk_unknown_plan", sub_sql, sub("S9001", plan_id="P99")),
        ("pk_duplicate", sub_sql, sub("S0001", phone="9000000002")),
        ("unique_phone", sub_sql, sub("S9003", phone=existing_phone)),
        ("not_null_name", sub_sql, sub("S9004", name=None, phone="9000000004")),
        ("fk_unknown_subscriber",
         "INSERT INTO tickets VALUES ('T9999','S9999','2026-10-01 10:00:00','billing','app','Low','Delhi','A01',5.0,'test')", ()),
    ]
    rows = []
    for name, sql, params in tests:
        raised, message = try_insert(con, sql, params)
        rows.append({"test": name, "raised": raised, "message": message})

    # defaults: insert without country and support_calls_30d, read them back, roll back
    con.execute("BEGIN")
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr,"
                " autopay, retention_offer_declined, churned) VALUES ('S9005','Test User','9000000005','Delhi','P01',"
                "'month-to-month',12,299,1,0,0)")
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9005'").fetchone()
    con.execute("ROLLBACK")
    rows.append({"test": "defaults", "raised": False, "message": "country=%s;support_calls_30d=%s" % (country, calls)})
    return rows


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)                                      # a fresh database every run
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")                # keep the pragma on after executescript
    load(con)

    pd.DataFrame(constraint_tests(con)).to_csv("outputs/constraint_tests.csv", index=False, lineterminator="\n")
    counts = [{"table": t, "rows": con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]}
              for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]]
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False, lineterminator="\n")   # measured after the rollbacks
    con.close()
    print(pd.DataFrame(counts).to_string(index=False))
    print(open("outputs/constraint_tests.csv").read())


if __name__ == "__main__":
    main()

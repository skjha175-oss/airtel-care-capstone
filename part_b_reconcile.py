"""Part B, Task 4: prove that SQLite, pandas and DuckDB agree.

Why numbers are compared within 0.01 + 1e-9 and not exactly: SQLite's ROUND() rounds a half away from zero while
pandas' round() rounds a half to the even digit, so the two engines can differ by 0.01 on an exact half
(q08, S1861: SQLite -15.63 against pandas -15.62). abs(a - b) is then 0.010000000000001563, so the comparison
must be abs(a - b) <= 0.01 + 1e-9 (a literal <= 0.01 would fail on exactly that row).

Run (after build_db.py and run_queries.py):  python part_b_reconcile.py
Writes outputs/subscriber_features.csv, sql_pandas_reconciliation.csv, q01_unpaged_rows.txt, engine_comparison.csv.
DuckDB is optional at import time so that the pandas half still runs on a machine without it; with DuckDB installed
(requirements.txt) the script also writes the DuckDB row of the reconciliation and the DuckDB timings.
"""
import os
import re
import shutil
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

try:
    import duckdb
except ImportError:                      # pragma: no cover - only on a machine without DuckDB
    duckdb = None

TOL = 0.01 + 1e-9
DB = "data/care.db"


def load_queries(path="queries.sql"):
    parts = re.split(r"^-- name: (\w+)\s*$", open(path, encoding="utf-8").read(), flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def same(sql_df, other_df):
    """True when both frames have the same columns, the same row count and equal values
    (numbers within 0.01 + 1e-9, everything else exactly)."""
    if list(sql_df.columns) != list(other_df.columns) or len(sql_df) != len(other_df):
        return False
    for col in sql_df.columns:
        a, b = sql_df[col].reset_index(drop=True), other_df[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            if not np.isclose(a.astype(float), b.astype(float), atol=TOL, rtol=0, equal_nan=True).all():
                return False
        elif not (a.astype(str) == b.astype(str)).all():
            return False
    return True


# ------------------------------------------------------------------ the pandas versions of the queries
def pandas_q02(t):
    merged = t["subscribers"].merge(t["plans"], on="plan_id", how="inner")
    g = merged.groupby("plan_id").agg(subscribers=("subscriber_id", "size"), avg_charges_inr=("monthly_charges_inr", "mean"),
                                      churned=("churned", "sum")).reset_index()
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100.0 * g["churned"] / g["subscribers"]).round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id").reset_index(drop=True)


def pandas_q03(t):
    merged = t["plans"].merge(t["subscribers"][["subscriber_id", "plan_id"]], on="plan_id", how="left")
    g = merged.groupby(["plan_id", "plan_name"], as_index=False)["subscriber_id"].count()   # count() skips the NaN of P08
    return g.rename(columns={"subscriber_id": "subscribers"}).sort_values("plan_id").reset_index(drop=True)


def pandas_q05(t):
    tk = t["tickets"]
    billing = set(tk.loc[tk["category"] == "billing", "subscriber_id"])
    router = set(tk.loc[tk["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pandas_q07(t):
    d = t["subscribers"][["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    g = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = g.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g.transform("mean").round(2)
    return d[d["row_num"] <= 3].reset_index(drop=True)


def pandas_q08(t):
    u = t["monthly_usage"].sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev"] = g.shift(1)
    u["ma3"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    o = u[u["month"] == "2026-10"]
    return pd.DataFrame({"subscriber_id": o["subscriber_id"], "usage_oct_gb": o["data_gb"], "usage_sep_gb": o["prev"],
                         "usage_change_pct": (100.0 * (o["data_gb"] - o["prev"]) / o["prev"]).round(2),
                         "usage_3m_avg_gb": o["ma3"].round(2)}).sort_values("subscriber_id").reset_index(drop=True)


PANDAS = {"q02_plan_summary": pandas_q02, "q03_plan_leftjoin": pandas_q03, "q05_set_operations": pandas_q05,
          "q07_top_per_city": pandas_q07, "q08_usage_trend": pandas_q08}


def best_of(fn, repeat=3):
    """Smallest wall-clock seconds over a few runs (informational only)."""
    best = None
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start) if best is not None else time.perf_counter() - start
    return round(best, 4)


def main():
    if not os.path.exists("outputs/sql_q09_features.csv"):
        sys.exit("run python run_queries.py first")
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    queries = load_queries()
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    tables = {n: pd.read_sql_query("SELECT * FROM %s" % n, con) for n in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]}
    sql = {n: pd.read_sql_query(q, con) for n, q in queries.items()}

    rows = []
    for name, fn in PANDAS.items():
        other = fn(tables)
        rows.append({"query": name.split("_")[0], "engine": "pandas", "rows_sql": len(sql[name]), "rows_other": len(other),
                     "match": same(sql[name], other)})

    timing = []
    if duckdb is not None:
        dcon = duckdb.connect()
        dcon.register("subscribers", tables["subscribers"])
        dcon.register("monthly_usage", tables["monthly_usage"])
        other = dcon.sql(queries["q07_top_per_city"]).df()
        rows.append({"query": "q07", "engine": "duckdb", "rows_sql": len(sql["q07_top_per_city"]), "rows_other": len(other),
                     "match": same(sql["q07_top_per_city"], other)})
    else:
        print("WARNING: DuckDB is not installed here, so the duckdb row and the DuckDB timings were NOT produced. "
              "Run `pip install -r requirements.txt` and `python part_b_reconcile.py` again to write them.")
    pd.DataFrame(rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False, lineterminator="\n")

    # q01 without LIMIT / OFFSET
    unpaged = re.sub(r"\s*LIMIT\s+\d+\s+OFFSET\s+\d+", "", queries["q01_filter"])
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write("%d\n" % len(pd.read_sql_query(unpaged, con)))

    # engine timings for q07 and q08
    for name in ["q07_top_per_city", "q08_usage_trend"]:
        q = name.split("_")[0]
        timing.append({"engine": "sqlite", "query": q, "seconds": best_of(lambda: con.execute(queries[name]).fetchall())})
    for name in ["q07_top_per_city", "q08_usage_trend"]:
        timing.append({"engine": "pandas", "query": name.split("_")[0], "seconds": best_of(lambda: PANDAS[name](tables))})
    if duckdb is not None:
        for name in ["q07_top_per_city", "q08_usage_trend"]:
            timing.append({"engine": "duckdb", "query": name.split("_")[0],
                           "seconds": best_of(lambda: dcon.sql(queries[name]).df())})
    pd.DataFrame(timing).to_csv("outputs/engine_comparison.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(timing).to_string(index=False))


if __name__ == "__main__":
    main()

# Airtel Care and Retention Desk: build and evaluate a churn model and a grounded care assistant

All data in this repository is synthetic (produced by `generate_data.py`); Airtel's real subscribers, tickets, plans and
policies are never used. Money is in Indian Rupees (INR).

**Status of this submission.** Parts A and B are built and verified, with one exception that is stated openly: DuckDB could
not be installed in the offline sandbox that built this repository, so the DuckDB row of
`outputs/sql_pandas_reconciliation.csv` and the DuckDB rows of `outputs/engine_comparison.csv` are **not yet written**. Run
`pip install -r requirements.txt` and `python part_b_reconcile.py` once on a machine with DuckDB to add them (the code for them
is committed). Parts C to E are not built yet; their sections are marked *to be added*.

## How to run

Python 3.12 or newer. Run every command from the repository root, in this order:

```bash
pip install -r requirements.txt
python generate_data.py        # prints: 2450 3582 8 30 16 40 14 ; writes the 8 files in data/
python part_a_ingest.py        # paginated ticket ingest        -> outputs/ingest_report.json
python part_a_clean.py         # audit, clean, imputation test  -> data/clean/*.csv, outputs/audit_report.csv,
                               #                                   rejected_rows.csv, clean_log.json, imputation_experiment.csv
python schema_check.py         # schema validation, raw + clean -> outputs/validation_report.csv
python build_db.py             # data/care.db + constraint proofs -> outputs/db_counts.csv, constraint_tests.csv
python run_queries.py          # the nine named queries          -> outputs/sql_<name>.csv
python part_b_reconcile.py     # SQLite vs pandas vs DuckDB; copies q09 -> outputs/subscriber_features.csv,
                               #   sql_pandas_reconciliation.csv, q01_unpaged_rows.txt, engine_comparison.csv
```

Parts C to E: *to be added* (their commands will be appended here, in order).

`requirements.txt` pins the exact versions used (Python 3.12.3, NumPy 2.5.4, pandas 3.0.6, requests 2.34.2) plus
`duckdb==2.0.1`, the version named in the brief, which I could not run (see Status).
The brief's reference run used newer versions (pandas 3.1.1, Python 3.15.2); every exact value of Part A matched anyway.
`CARE_API_TOKEN` is optional; without it the public stand-in token `demo-key` is used. The token is never printed or written
to a file, and no `.env` file or real key is committed.

## Part A: ingest, validate and clean (what was produced and measured)

| File | What it holds |
|---|---|
| `outputs/ingest_report.json` | 3,594 rows fetched in 83 calls (72 pages with data, 9 rate-limited, 1 timeout, 19 simulated seconds of waiting); 12 duplicates removed, 3,582 unique tickets; a request without the header got 401 and was not retried |
| `outputs/audit_report.csv` | the 14 audit checks on the raw subscriber export |
| `outputs/validation_report.csv` | schema violations: 1,255 raw rows break at least one rule, 0 clean rows do |
| `data/clean/subscribers.csv` | 2,388 subscribers, 19 columns |
| `data/clean/tickets.csv` | 3,568 tickets (76 still open, empty `resolution_hours`) |
| `data/clean/monthly_usage.csv` | 14,328 usage rows |
| `outputs/rejected_rows.csv` | 98 rejected records: 12 subscribers (5 missing plan, 7 unknown plan), 14 orphan tickets, 72 orphan usage rows |
| `outputs/clean_log.json` | cleaning counters; `sha256_run1` equals `sha256_run2`, so two full runs write the same file |
| `outputs/imputation_experiment.csv` | mean absolute error in INR of three ways to impute a hidden monthly charge |

Notes on choices the brief left open: the median used to impute `tenure_months` and `support_calls_30d` is a whole number
here (30 and 1), so the integer cast loses nothing; `monthly_charges_inr` is written as a whole number because every value
is whole; `created_at` in `data/clean/tickets.csv` is written as `YYYY-MM-DD HH:MM:SS`.

### A-1. The three audit findings that would distort a churn model most

The raw `contract` column has 13 distinct spellings for 3 real values (`contract_distinct_raw` = 13), and 1,136 of the 2,450
rows break the allowed list, so contract, a classic churn driver, would be split into 13 groups if it were encoded as it
arrives. Tenure and monthly charges are also churn drivers, and they are damaged: `missing_tenure_months` 90,
`tenure_out_of_range` 6 (values such as 999 and −4), `missing_monthly_charges_inr` 60 and `monthly_charges_not_positive` 8,
so a few impossible values would dominate a scaled feature or a tree split and the placeholders would turn numeric columns
into text. The duplicates (`exact_duplicate_rows` 30 and `key_duplicate_rows_after_exact` 20, about 2 percent of the file)
would count some subscribers twice and could put the same subscriber in both the training and the test split, which makes the
model look better than it is; the 20 stale copies also carry an old charge that is INR 50 different.

### A-2. Trade-off: how to impute the monthly charge

I imputed `monthly_charges_inr` with the median of the remaining charges of the same `plan_id`. On 200 hidden charges the
mean absolute error was INR 50.25 for `plan_median`, INR 187.15 for `global_median` and INR 194.38 for `global_mean`
(`outputs/imputation_experiment.csv`). A wrong choice would therefore have put the charge off by about INR 137 to INR 144 more
per imputed subscriber (136.90 and 144.13), which is about INR 9,300 to INR 9,800 of extra absolute error over the 68
subscribers whose charge was imputed (136.90 × 68 and 144.13 × 68). My choice costs two things: it needs a trustworthy
`plan_id` (the 12 subscribers without a usable plan are rejected before imputation) and enough rows per plan (the seven plans
have 165 to 539 subscribers each), and it uses nothing else about the subscriber. The global median would be better when
`plan_id` cannot be trusted, or for a newly launched plan with only a handful of subscribers, where a plan median built from
a few rows is noisier than the median of everyone.

## Part B: relational layer and SQL answers

| File | What it holds |
|---|---|
| `schema.sql`, `build_db.py` | five constrained tables in `data/care.db` (git-ignored); `PRAGMA foreign_keys = ON` on every connection |
| `outputs/db_counts.csv` | plans 8, subscribers 2,388, agents 30, tickets 3,568, monthly_usage 14,328 |
| `outputs/constraint_tests.csv` | five inserts, all rejected with the expected message, plus the defaults row `country=India;support_calls_30d=0`; every test is rolled back |
| `queries.sql`, `outputs/sql_q01_filter.csv` ... `sql_q09_features.csv` | the nine named queries (run by the provided `run_queries.py`) |
| `outputs/subscriber_features.csv` | copy of the q09 output: 2,388 rows, 15 columns, in `subscriber_id` order; `tickets_90d` sums to 3,568 (623 empty), `high_priority_tickets` to 725 (1,771 empty), 642 empty `avg_resolution_hours`, `churned` sums to 331 |
| `outputs/sql_pandas_reconciliation.csv` | q02, q03, q05, q07, q08 recomputed in pandas: five rows, all `match` true. **The DuckDB row for q07 is missing until `part_b_reconcile.py` is run where DuckDB is installed.** |
| `outputs/q01_unpaged_rows.txt` | `31`: the q01 filter without its LIMIT/OFFSET |
| `outputs/engine_comparison.csv` | seconds for q07 and q08 in SQLite and pandas (DuckDB rows missing, same reason) |

Checked values: q01 first row S0995 Arjun Reddy, Pune, 849 and last row S2398 Arjun Das, Delhi, 749; q02 has 7 rows (P01 539
subscribers, 360.50, 6.49; P04 190, 1060.58, 24.21; P07 165, 1254.15, 38.18); q03 shows P08 with 0 subscribers; q04 returns
only A30 Anita Gupta; q05 gives 1,501 / 1,261 / 240 / 642; q06 runs from S1210 (78.4) to S1770 (63.0); q07's third Jaipur row
is S0342, 1299, 3, 3, 2, 652.75; q08 gives S0001 28.1, 21.8, 28.9, 24.6 and S0002 30.0, 29.0, 3.45, 28.87. The one cell where
SQLite and pandas disagree is q08 S1861 (SQLite -15.63, pandas -15.62): the difference is 0.010000000000001563, which is why
`part_b_reconcile.py` compares with `abs(a - b) <= 0.01 + 1e-9`.

Design notes: `monthly_charges_inr` is declared `NUMERIC` so whole rupee amounts stay whole; an empty `cancellation_reason`
or `signup_date` is stored as NULL (both columns allow it); `autopay` is stored as 1 for Yes and 0 for No; only the three
required columns are rounded in SQL (`usage_change_pct`, `usage_3m_avg_gb`, `avg_resolution_hours`), plus the decimals of q02,
q06 and q07 for readability.

### B-1. Trade-off: which engine for a nightly job on 100 million rows, and UNION against UNION ALL

My measured seconds come from tables of 2,388 and 14,328 rows, so they cannot rank engines at 100 million rows and I will
not pretend they do: q07 took 0.0059 s in SQLite and 0.0038 s in pandas, q08 took 0.0232 s in SQLite and 0.0339 s in pandas
(`outputs/engine_comparison.csv`); the DuckDB seconds are missing because DuckDB could not be installed in my sandbox. Those
differences are milliseconds on a table that fits in a cache. For the nightly job I would nevertheless choose **DuckDB**, and
that choice is a reasoned one, not a measured one: q07 and q08 are read-only window and group-by queries, DuckDB runs the same
SQL as SQLite (the q07 text is reused unchanged in the script), it is columnar and multi-threaded and can spill to disk,
whereas pandas must hold every column in memory at once and SQLite is a single-threaded row store. I would confirm it by running
`part_b_reconcile.py` with DuckDB installed and, better, on a 100-million-row copy before committing to it.
From q05, `UNION ALL` gives 1,501 and `UNION` gives 1,261: the difference of 240 is exactly `n_intersect`, the subscribers who
raised both a billing and a router ticket, counted twice by `UNION ALL` (1,501 = 1,261 + 240). `UNION` is right when the question
is about distinct people (how many subscribers did we touch?); `UNION ALL` is right when counting events or rows, when the two
sides cannot overlap, or when a duplicate-removing sort is too expensive and duplicates do not matter.

### B-2. What each failed insert prevented

- `fk_unknown_plan` (plan P99): a subscriber on a plan that does not exist; without the key that subscriber would silently
  disappear from every plan join (q02's INNER JOIN would not count it) and plan revenue and churn would be understated.
- `pk_duplicate` (a second S0001): the same person twice; without the key churn and tickets are double counted and the same
  subscriber can land in both the training and the test split in Part D.
- `unique_phone` (a reused phone): two subscribers sharing one number; without the constraint an outreach call or an SMS goes to
  the wrong person or twice to the same one, and identity matching breaks.
- `not_null_name` (NULL name): a subscriber nobody can address; without it the call list and every report show blanks and name-based
  tools fail later.
- `fk_unknown_subscriber` (ticket for S9999): a ticket that belongs to nobody; without the key ticket counts and resolution times
  are inflated while no subscriber's churn features can ever see them (Part A rejected 14 such tickets for the same reason).

## Parts C to E

*To be added.* The README will hold B-1, B-2 above, C-1 to C-4, D-1 to D-5, E-1 to E-4, the trade-off ledger and
the decision memo once those Parts are built and measured.

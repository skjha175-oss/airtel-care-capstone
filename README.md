# Airtel Care and Retention Desk: build and evaluate a churn model and a grounded care assistant

All data in this repository is synthetic (produced by `generate_data.py`); Airtel's real subscribers, tickets, plans and
policies are never used. Money is in Indian Rupees (INR).

**Status of this submission.** Part A is finished and verified. Parts B to E are not built yet; their sections below are
marked *to be added*, and the "How to run" list contains only the commands that exist today.

## How to run

Python 3.12 or newer. Run every command from the repository root, in this order:

```bash
pip install -r requirements.txt
python generate_data.py        # prints: 2450 3582 8 30 16 40 14 ; writes the 8 files in data/
python part_a_ingest.py        # paginated ticket ingest        -> outputs/ingest_report.json
python part_a_clean.py         # audit, clean, imputation test  -> data/clean/*.csv, outputs/audit_report.csv,
                               #                                   rejected_rows.csv, clean_log.json, imputation_experiment.csv
python schema_check.py         # schema validation, raw + clean -> outputs/validation_report.csv
```

Parts B to E: *to be added* (their commands will be appended here, in order).

`requirements.txt` pins the exact versions used (Python 3.12.3, NumPy 2.5.4, pandas 3.0.6, requests 2.34.2).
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

## Parts B to E

*To be added.* The README will hold A-1 and A-2 above, B-1, B-2, C-1 to C-4, D-1 to D-5, E-1 to E-4, the trade-off ledger and
the decision memo once those Parts are built and measured.

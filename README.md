# Airtel Care and Retention Desk: build and evaluate a churn model and a grounded care assistant

All data in this repository is synthetic (produced by `generate_data.py`); Airtel's real subscribers, tickets, plans and
policies are never used. Money is in Indian Rupees (INR).

**Status of this submission.** Parts A, B, C and D are built and verified. One point about Part D is stated openly: the SMOTE
row was produced by a local copy of the SMOTE algorithm because imbalanced-learn could not be installed in the offline sandbox that
built the code (the script uses the real library automatically when it is installed, and `outputs/split_and_baseline.json` says
which one ran). Part E is not built yet; its section is marked *to be added*.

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

```bash
python part_c_stats.py         # Part C statistics -> outputs/descriptives.csv, outliers.csv, outlier_cutoffs.csv, sampling.csv,
                               #   clt.json, hypothesis_tests.csv, hypothesis_details.csv, confidence_intervals.csv,
                               #   error_rates.csv, chart_titles.csv
pytest -q tests/test_charts.py > outputs/pytest_charts.txt    # needs pytest; run from the repository root (pytest.ini sets the path)
```

```bash
python part_d_model.py         # Part D -> outputs/split_and_baseline.json, leakage_scan.csv, leakage_model_comparison.csv,
                               #   model_comparison.csv, imbalance_comparison.csv, threshold_table.csv,
                               #   threshold_table_doubled_cost.csv, chosen_threshold.json, lr_coefficients.csv,
                               #   churn_scores.csv, churn_scores_summary.json
```

Part E: *to be added* (its commands will be appended here, in order).

`requirements.txt` pins the exact versions used (Python 3.12.3, NumPy 2.5.4, pandas 3.0.6, requests 2.34.2). `duckdb==2.0.1`
is the version named in the brief; the DuckDB step of Part B was run in a Colab notebook, whose Python and library versions
differ from the ones above, which is why its timings differ from the SQLite and pandas timings measured on my own machine.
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
| `outputs/sql_pandas_reconciliation.csv` | q02, q03, q05, q07, q08 recomputed in pandas and q07 also in DuckDB: six rows, all `match` true |
| `outputs/q01_unpaged_rows.txt` | `31`: the q01 filter without its LIMIT/OFFSET |
| `outputs/engine_comparison.csv` | seconds for q07 and q08 in SQLite, pandas and DuckDB (six rows) |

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

My measured seconds come from tables of 2,388 and 14,328 rows, so they show a direction, not a result at 100 million rows
(`outputs/engine_comparison.csv`, one run of `part_b_reconcile.py`, best of three): q07 took 0.0206 s in SQLite, 0.0143 s in
pandas and 0.0121 s in DuckDB; q08 took 0.103 s in SQLite, 0.0906 s in pandas and 0.0157 s in DuckDB. On q07 the three engines are
within a few milliseconds of each other; on q08, the query with window functions over 14,328 rows, DuckDB was about 6.6 times
faster than SQLite and about 5.8 times faster than pandas. For the nightly job I would choose **DuckDB**: it is the fastest on
both queries here, it runs the same SQL as SQLite (the q07 text is reused unchanged in the script and matched, row for row),
and it is columnar and multi-threaded and can spill to disk, whereas pandas must hold every column in memory at once and SQLite
is a single-threaded row store. What this choice costs: another dependency to install and pin, a different SQL dialect at the
edges, and no proof yet at 100 million rows; I would time it on a copy of that size before committing to it.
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

## Part C: statistical evidence

Closed tickets are the 3,492 rows of `data/clean/tickets.csv` with a `resolution_hours` value. Everything is written by
`part_c_stats.py`; the chart functions are in `charts.py` and their tests in `tests/test_charts.py` (with the two-line
`pytest.ini`). No image is saved or committed.

| File | Result |
|---|---|
| `outputs/descriptives.csv` | n 3,492, mean 26.07 h, median 21.9 h, sample sd 16.71, population sd 16.70, skew 2.06, Q1 14.9, Q3 32.9 |
| `outputs/outliers.csv`, `outlier_cutoffs.csv` | IQR rule at 1.0 / 1.5 / 3.0: 254 / 160 / 34 tickets (cut-offs 50.9 / 59.9 / 86.9 h); z-score 3: 64 tickets (76.18 h) |
| `outputs/sampling.csv` | srs 400 rows (mean error 0.49 h, city TVD 0.063); stratified 399 rows (1.36 h, 0.002); convenience 400 rows (2.94 h, 0.828) |
| `outputs/clt.json` | empirical sd of 500 sample means 2.43 against a theoretical standard error of 2.36 (ratio 1.03); skew 0.52 for the means against 2.06 for the tickets |
| `outputs/hypothesis_tests.csv`, `hypothesis_details.csv` | T1 7.30, T2 -1.34, T3 4.82, T4 12.38, T5 42.39 (details below) |
| `outputs/confidence_intervals.csv` | 95% intervals of the four metros: Bengaluru 22.35 to 24.74, Delhi 24.49 to 27.20, Hyderabad 28.19 to 32.06, Mumbai 24.57 to 27.10 |
| `outputs/error_rates.csv` | rejection rate 0.0685 (true mean 24, n 40), 0.26 (28, 40), 0.0555 (24, 160), 0.8915 (28, 160) |
| `outputs/chart_titles.csv` | the finding, with its number, stated by each chart |
| `outputs/pytest_charts.txt` | the output of `pytest -q tests/test_charts.py` (pytest 9.2.0, run in a Colab notebook): `6 passed` |

The six chart assertions are: the title of each of the three charts contains a digit; the bar chart's y axis starts at 0 and it has no
legend; the histogram has more than five bars. pytest could not be installed in the offline sandbox that built the code, so
`pytest -q tests/test_charts.py` was run in a Colab notebook (Python 3.13, pytest 9.2.0) from the repository root and its output is
committed as `outputs/pytest_charts.txt`.

### C-1. The five tests

- **T1, one-sample t (closed tickets against 24 h).** H0: the mean resolution time is 24 hours; H1: it is not 24 (two-sided).
  One group compared with a fixed target, with the spread estimated from the data, so a t test and not a z test. t = 7.30,
  df 3,491, p = 3.4e-13, reject H0. In plain words: tickets take 26.1 hours on average, not 24, and that gap is far too big to be luck.
- **T2, two-sample t (weekday against weekend tickets).** H0: the two means are equal; H1: they differ. The two groups are
  different tickets, so they are independent, not paired. t = -1.34, df 3,490, p = 0.180, fail to reject H0. In plain words:
  weekday tickets average 25.8 h and weekend tickets 26.7 h, and a gap this small could easily be chance, so we have no evidence
  that weekends are slower.
- **T3, paired t (30 agents, before and after the training).** H0: the mean of hours_before minus hours_after is 0; H1: it is not 0.
  The same 30 agents are measured twice, so the differences are what matters, not two separate groups. t = 4.82, df 29,
  p = 4.2e-5, reject H0. In plain words: agents got faster by 2.47 hours on average after the training, which is unlikely to be chance.
- **T4, one-way ANOVA (four metro cities).** H0: all four cities have the same mean resolution time; H1: at least one differs.
  More than two groups, and one ANOVA keeps the error rate at 5% where six pairwise t tests would not. F = 12.38, df 3 between
  (2,217 within), p = 5.0e-8, reject H0. In plain words: the cities are not equally fast (means 23.5, 25.8, 30.1 and 25.8 h for
  Bengaluru, Delhi, Hyderabad and Mumbai); the test does not say which one, but Hyderabad's interval (28.19 to 32.06) sits above Bengaluru's (22.35 to 24.74).
- **T5, chi-square test of independence (metro city against channel).** H0: the channel mix does not depend on the city; H1: it does.
  Both variables are categories and the data are counts in a table, so neither a t test nor an ANOVA applies (smallest expected
  count 94, far above the usual minimum of 5). chi-square = 42.39, df 6, p = 1.5e-7, reject H0. In plain words: customers do not
  use the channels in the same way everywhere; in Hyderabad 50% of tickets come by call against 34% in the other metros, and 29% by app against 42%.

### C-2. Trade-off: sample size, Type I error and power

At a true mean of 24 hours (H0 true) the test rejected in 6.85% of 2,000 studies at 40 tickets and in 5.55% at 160 tickets, so
the measured Type I error rate is near the 5% target and closer to it with the larger sample (the tickets are right-skewed, skew 2.06,
which makes the t test a little too eager at n = 40). At a true mean of 28 hours the power (1 minus the Type II error rate) is 0.26 at 40
tickets, so the study misses a real 4-hour slowdown 74% of the time, and 0.8915 at 160 tickets, so it misses it 11% of the time.
Moving from 40 to 160 tickets costs 120 more tickets to review per study (four times the work) and buys 63 points of power (0.26 to 0.89).

### C-3. The three charts

- **`chart_city_bar`.** Audience: the regional care managers. Message: "Hyderabad tickets take 30.1 h to resolve, 6.6 h longer than
  Bengaluru". A bar chart fits because it compares one number across four categories, and a baseline at zero keeps the bar lengths honest.
- **`chart_resolution_hist`.** Audience: the care leadership that owns the resolution promise. Message: "Median ticket takes 21.9 h but
  the slowest 10% take over 46 h". A histogram fits because the message is about the shape of the distribution (a long right tail),
  which a bar of averages would hide.
- **`chart_corr_heatmap`.** Audience: the data scientists who will build the churn model in Part D. Message: "retention_offer_declined has
  the strongest link to churn (r = 0.82)", which is a warning that this column is recorded as part of the cancellation process and may leak
  the answer. A heatmap fits because it shows every pairwise relationship in one compact picture, with colour for sign and strength.
  (The titles are written by the chart code and saved in `outputs/chart_titles.csv`.)

### C-4. Trade-off: which rule sends slow tickets to manual review

I would use the **IQR rule with multiplier 1.5**: it flags every ticket slower than 59.9 hours, which is 160 tickets, 4.58% of the closed
tickets, about two a day over the 90-day window. A stricter rule (IQR 3.0, cut-off 86.9 h) sends only 34 tickets (0.97%) and so misses 126 tickets
that took between 59.9 and 86.9 hours, which are already more than twice the median. A looser rule (IQR 1.0, cut-off 50.9 h) sends 254 tickets
(7.27%), 94 more reviews for tickets that are only moderately slow. The z-score rule at 3 (cut-off 76.18 h) sends 64 tickets and misses 96 of the
IQR 1.5 tickets, because the mean and standard deviation it uses are themselves pulled up by the long tail, whereas the quartiles are not.
My choice costs 160 reviews against 34, so if reviewers can handle only a few tickets a day I would fall back to IQR 3.0.

## Part D: churn model, leakage check and outreach threshold

Everything is written by `part_d_model.py` from `outputs/subscriber_features.csv` (2,388 subscribers, 331 churned), read in file order.
Split: `train_test_split(test_size=0.2, random_state=42, stratify=y)` gives 1,910 training rows (265 churners) and 478 test rows
(66 churners); every model sits in `make_pipeline(SimpleImputer(median), StandardScaler(), model)` fitted on training rows only.

| File | Result |
|---|---|
| `outputs/split_and_baseline.json` | lazy model: accuracy 0.8619, recall 0; SMOTE training set 3,290 rows with 1,645 churners (`smote_implementation` says which SMOTE ran) |
| `outputs/leakage_scan.csv` | `retention_offer_declined` 0.923 and `cancellation_reason` 1.000 flagged; the nine real features 0.52 to 0.72 |
| `outputs/leakage_model_comparison.csv` | clean test AUC 0.860; with the two leaks 1.000 |
| `outputs/model_comparison.csv` | 16 models, 5-fold cross-validation on the training rows (all within 0.02 of the reference means) |
| `outputs/imbalance_comparison.csv` | none / class weights / SMOTE on the 478 test rows at 0.5 |
| `outputs/threshold_table.csv`, `chosen_threshold.json` | net-value threshold 0.30 (INR 27,160); F1-optimal threshold 0.25 (INR 26,700) |
| `outputs/threshold_table_doubled_cost.csv` | the same table with the contact cost doubled to INR 1,000 (used in D-4) |
| `outputs/lr_coefficients.csv` | 12 standardised coefficients |
| `outputs/churn_scores.csv`, `churn_scores_summary.json` | out-of-fold probabilities for all 2,388 subscribers; AUC 0.873; High 352 / Medium 260 / Low 1,776 subscribers with churn rates 0.5625 / 0.1923 / 0.0467 |

**About SMOTE.** The sandbox had no internet, so imbalanced-learn was not installed and the script used `smote_fit_resample`, a local
copy of the same algorithm (5 neighbours, one uniform step per synthetic row, `RandomState(42)`). Its row, accuracy 0.7929,
precision 0.3740, recall 0.7424, F1 0.4975, matches the brief's reference values (0.793, 0.374, 0.742, 0.498) to the third decimal. To use the real
library, run `pip install imbalanced-learn==0.14.2` and `python part_d_model.py` again; nothing else changes.

### D-1. The leaks and how to catch the next one

`cancellation_reason` (single-feature AUC 1.000) and `retention_offer_declined` (0.923) are the leaks. Both are recorded as part of the
cancellation process: a reason exists only for subscribers who left, and a retention offer is declined during the conversation that
follows a cancellation request. Both therefore come into being after the moment we want to predict, when the subscriber is still on
the books, so they tell the model the answer instead of a reason to expect it. Adding them lifts the test AUC from 0.860 to 1.000 and makes one
coefficient 3.64 against a median of 0.17 for the others (21 times larger, `leakage_model_comparison.csv`). One check in production would catch
a similar column early: scan every new column with a single-feature AUC on the training data and block anything at 0.90 or higher until
someone confirms the column's timestamp is earlier than the prediction date, which is what `leakage_scan.csv` does.

### D-2. Trade-off: which model to ship

I would ship **logistic regression**: cross-validated AUC 0.878 (two-standard-deviation range 0.822 to 0.934), F1 0.545, and almost no overfitting
(train accuracy 0.902 against 0.898 in cross-validation). I reject **`dt_entropy`** (unlimited depth): it fits the training rows perfectly
(train accuracy 1.000) but cross-validated accuracy is 0.842 and its AUC is 0.671 (0.649 to 0.692), so it memorises. I also reject **`rf_100`**: train accuracy 0.9999
against 0.891 in cross-validation, an AUC of 0.851 that is below logistic regression's with a wider range (0.775 to 0.927), and a fit time of 0.154 s
against 0.006 s. Gradient boosting with learning rate 0.1 is the closest rival (AUC 0.870, range 0.824 to 0.916, F1 0.518), and its range
overlaps logistic regression's, so I cannot claim it is worse; I prefer logistic regression because it is as good and simpler. What the pick costs: it can
only draw straight-line relationships (no interactions unless I add them), so if the true churn pattern bends, a boosted model could overtake it with more data; in exchange it is
the easiest to explain, the fastest and the least likely to overfit.

### D-3. Trade-off: handling the imbalance

On the 478 test rows (`imbalance_comparison.csv`): no correction gives accuracy 0.885, precision 0.657, recall 0.348, F1 0.455;
class weights give 0.791, 0.373, 0.758, 0.500; SMOTE gives 0.793, 0.374, 0.742, 0.498. For a retention call list I would ship **class weights**: recall more than
doubles, from 0.348 to 0.758 (about 50 of the 66 churners found instead of 23), and the AUC does not move (0.860 against 0.860), so the same ranking is
simply cut at a more generous point. The cost is accuracy, down 9.4 points (0.885 to 0.791), and precision, down from 0.657 to 0.373, which means more calls to
subscribers who would have stayed. SMOTE gains nothing over class weights (recall 0.742, F1 0.498) and costs a synthetic training set of 3,290 rows and an extra library.
Because the final call list is cut by the rupee threshold of D-4, class weights and a lower threshold are largely two ways of doing the same thing.

### D-4. Trade-off: the threshold in rupees

The net-value threshold is **0.30**: 37 true positives and 33 false positives, INR 27,160 on the 478 test subscribers. The F1-optimal threshold is 0.25 (F1 0.544, 40 true
positives and 41 false positives, 81 calls instead of 70), which earns INR 26,700, so choosing it by F1 instead of by money loses **INR 460** and makes 11 more calls.
With the contact cost doubled to INR 1,000 (`threshold_table_doubled_cost.csv`) the picture changes completely: the old choice of 0.30 would now lose INR 7,840, only thresholds from 0.40 up
are profitable, and the net-value maximum moves to the top of the grid, 0.70, at INR 8,880. Because the grid stops at 0.70, the real optimum could be higher still; at that cost I would test thresholds beyond 0.70 before choosing.

### D-5. Reading the coefficients

Coefficients are on standardised features (`lr_coefficients.csv`). (1) `usage_change_pct` is the strongest at -0.94: subscribers whose data use is falling are the ones who leave, so a month-on-month usage drop should
trigger an outreach call before the subscriber asks to cancel. (2) The contract coefficients are -0.56 for two-year and -0.43 for one-year, against month-to-month as the baseline, so offering a month-to-month subscriber a
discounted move to a longer contract is a retention lever; `autopay` at -0.41 points the same way (a small saving for enrolling in autopay). On the other side `monthly_charges_inr` (+0.90) and `tickets_90d` (+0.61) mark the subscribers to look at first. What the coefficients do not prove is cause: they describe
patterns in observational data, so enrolling people in autopay or contracts need not make them stay (loyal customers may simply choose those options), and a falling usage may be a consequence of
already having decided to leave. Correlated columns such as `usage_change_pct` and `usage_3m_avg_gb` also share their effect, so single coefficients should not be over-read.

## Part E

*To be added.* The README will hold E-1 to E-4, the trade-off ledger and the decision memo once Part E is built and measured.

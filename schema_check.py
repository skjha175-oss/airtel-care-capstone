"""Part A, Task 4: validate subscriber records against a schema.

validate_record(record, schema) returns a list of (field, rule) pairs that the record breaks.
The validator never normalises anything: a contract written "One-Year" is a violation.

Run (after part_a_clean.py):  python schema_check.py     (writes outputs/validation_report.csv)
"""
import math
import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = ("", "NA", "null", "None")


def is_missing(value):
    """Empty after trimming, or one of NA, null, None."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() in MISSING


def safe_int(value):
    """int(value) or None; one bad value never crashes the run. '30.0' is not an integer."""
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def safe_float(value):
    """float(value) or None (nan and inf are not valid numbers here)."""
    try:
        x = float(str(value).strip())
    except (ValueError, TypeError):
        return None
    return x if math.isfinite(x) else None


def validate_record(record, schema):
    """Return the list of (field, rule) pairs the record breaks, checking required, type, min, max, allowed in that order."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue                                   # a missing value stops further checks on the field
        kind = rules["type"]
        if kind == "int":
            x = safe_int(value)
        elif kind == "float":
            x = safe_float(value)
        else:
            x = value if isinstance(value, str) else None
        if x is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and x < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and x > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and x not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def validate_file(path):
    """Run validate_record on every row of a CSV read as strings. Returns (Counter of (field, rule), rows_with_violation)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    counts, bad_rows = Counter(), 0
    for record in df.to_dict("records"):
        problems = validate_record(record, SCHEMA)
        counts.update(problems)
        bad_rows += bool(problems)
    return counts, bad_rows


def main():
    rows = []
    for stage, path in (("raw", "data/raw_subscribers.csv"), ("clean", "data/clean/subscribers.csv")):
        counts, bad_rows = validate_file(path)
        for (field, rule), n in sorted(counts.items()):
            rows.append({"stage": stage, "field": field, "rule": rule, "violations": n})
        rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": bad_rows})
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

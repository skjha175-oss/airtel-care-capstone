"""Part E1: validated extraction with retries, and the measurements of what each extra attempt buys and costs.

Run (after Part A):  python part_e_extract.py
Sample: the first 300 rows of data/clean/tickets.csv in ticket_id order, with clean_for_prompt applied.
Writes outputs/extraction_tradeoff.csv, extraction_results.csv, prompt_cleaning.json, extraction_quality.json.
"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE = 300
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Ask the model up to max_attempts times. A failed attempt is explained to the model in a feedback line placed
    before the MESSAGE: line, so that MESSAGE: <text> stays the last line of the prompt.
    Returns a dict: status (accepted/rejected), attempts, failure_reason (parse/validation/''), result, prompt_chars."""
    feedback, reason, prompt_chars = "", "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as err:
            reason, detail = "parse", "it was not a single JSON object (%s)" % str(err).split(":")[0]
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                        "prompt_chars": prompt_chars}
            reason, detail = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: %s. Reply again with only the JSON object." % detail
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": prompt_chars}


def load_sample():
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE)
    return tickets.reset_index(drop=True)


def run(sample, max_attempts):
    return [extract(row.ticket_id, clean_for_prompt(row.text), max_attempts) for row in sample.itertuples()]


def main():
    os.makedirs("outputs", exist_ok=True)
    sample = load_sample()

    rows, results_at_2 = [], None
    for max_attempts in (1, 2, 3):
        runs = run(sample, max_attempts)
        accepted = sum(r["status"] == "accepted" for r in runs)
        calls = sum(r["attempts"] for r in runs)              # a rejected ticket counts max_attempts calls
        rows.append({"max_attempts": max_attempts, "accepted": accepted, "rejected": len(runs) - accepted,
                     "mean_attempts": round(calls / len(runs), 4), "prompt_chars": sum(r["prompt_chars"] for r in runs)})
        if max_attempts == 2:
            results_at_2 = runs
    pd.DataFrame(rows).to_csv("outputs/extraction_tradeoff.csv", index=False, lineterminator="\n")

    detail = []
    for row, r in zip(sample.itertuples(), results_at_2):
        ok = r["status"] == "accepted"
        detail.append({"ticket_id": row.ticket_id, "status": r["status"], "attempts": r["attempts"],
                       "failure_reason": r["failure_reason"], "issue_type": r["result"]["issue_type"] if ok else "",
                       "urgency": r["result"]["urgency"] if ok else ""})
    results = pd.DataFrame(detail)
    results.to_csv("outputs/extraction_results.csv", index=False, lineterminator="\n")

    before = int(sample["text"].str.len().sum())
    after = int(sample["text"].map(clean_for_prompt).str.len().sum())
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after, "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    accepted = results[results["status"] == "accepted"].merge(sample[["ticket_id", "category"]], on="ticket_id")
    agree = (accepted["issue_type"] == accepted["category"].map(CATEGORY_TO_ISSUE)).mean()
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": int(len(accepted)), "issue_type_agreement": round(float(agree), 4)}, f, indent=2)

    for name in ["extraction_tradeoff.csv", "prompt_cleaning.json", "extraction_quality.json"]:
        print("==", name)
        print(open("outputs/" + name).read())
    print(results.groupby(["status", "attempts", "failure_reason"], dropna=False).size())


if __name__ == "__main__":
    main()
